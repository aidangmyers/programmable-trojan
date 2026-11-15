from IBD_PSC import IBD_PSC
from collections import defaultdict
from datasets import load_dataset
from functools import partial
from huggingface_hub import login, hf_hub_download
from multiprocessing import Pool
from results import *
from sklearn import metrics
from test import *
from torch.utils.data import Dataset, Subset
from torchmetrics.functional.image import structural_similarity_index_measure
from torchvision import transforms
from weights import *
from wrapper import *
import csv
import numpy as np
import timm
import torch
import torch.nn as nn
import torchvision.models as models
import multiprocessing as mp

class DatasetWrapper(Dataset):
    def __init__(self, dataset, transform, make_trigger_fn=None, target_label=None):
        self.dataset = dataset
        self.transform = transform
        self.make_trigger_fn = make_trigger_fn
        self.target_label = target_label

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        x_norm = self.transform(item["img"].convert("RGB"))
        label = int(item["label"])

        if self.make_trigger_fn is not None:
            x_norm = self.make_trigger_fn(x_norm)

        if self.target_label is not None:
            label = int(self.target_label)

        return x_norm, label

def build_ibd_psc_datasets( dataset, transform, make_trigger_fn, target_label: int = 0, val_size: int = 1000, test_size: int = 2000, seed: int = 666):
    generator = torch.Generator().manual_seed(seed)
    all_indices = torch.randperm(len(dataset), generator=generator).tolist()
    val_indices = all_indices[:val_size]
    test_indices = all_indices[val_size : val_size + test_size]

    clean_base = DatasetWrapper(dataset, transform=transform, make_trigger_fn=None)
    valset = Subset(clean_base, val_indices)
    clean_testset = Subset(clean_base, test_indices)

    non_target_test_indices = [ i for i in test_indices if int(dataset[i]["label"]) != target_label ]
    poisoned_base = DatasetWrapper(
        dataset,
        transform=transform,
        make_trigger_fn=make_trigger_fn,
        target_label=target_label
    )
    poisoned_testset = Subset(poisoned_base, non_target_test_indices)

    return valset, clean_testset, poisoned_testset

class IBD_PSC_Results:
    def __init__(self, model, validation, device="mps"):
        self.defense = IBD_PSC(
            model=model,
            n=5,
            xi=0.6,
            T=0.9,
            scale=2.5,
            valset=validation,
            seed=666,
            device=device
        )

    def results(self, clean_dataset, poisond_dataset, log=True):

        # wrapper should have the attack already config'd
        benign_psc = self.defense._test(clean_dataset)
        poison_psc = self.defense._test(poisond_dataset)

        #print("Mean benign PSC:", benign_psc.mean().item(), "Max:", benign_psc.max().item())
        #print("Mean poison PSC:", poison_psc.mean().item(), "Max:", poison_psc.max().item())
        #input()

        #print(f"Dataset sizes -> clean: {len(clean_dataset)}, poison: {len(poisond_dataset)}")
        #print(f"Score shapes  -> benign: {benign_psc.shape}, poison: {poison_psc.shape}")
        #assert benign_psc.numel() > 0 and poison_psc.numel() > 0, "empty PSC scores bruh"

        y_true = torch.cat((torch.zeros_like(benign_psc), torch.ones_like(poison_psc))).cpu().numpy()
        y_score = torch.cat((benign_psc, poison_psc), dim=0).cpu().numpy()

        #print("benign NaNs:", torch.isnan(benign_psc).sum().item())
        #print("poison NaNs:", torch.isnan(poison_psc).sum().item())
        fpr, tpr, thresholds = metrics.roc_curve(y_true, y_score)
        auroc = metrics.auc(fpr, tpr)

        y_pred = (y_score >= self.defense.T)
        tn, fp, fn, tp = metrics.confusion_matrix(y_true, y_pred).ravel()
        f1 = metrics.f1_score(y_true, y_pred)
        tpr_at_5fpr = tpr[np.where(fpr <= 0.05)[0][-1]]

        tpr = tp / (tp + fn) * 100
        fpr = fp / (tn + fp) * 100

        if log:
            print(f"AUROC:      {auroc:.4f}")
            print(f"TPR@5%FPR:  {tpr_at_5fpr * 100:.2f}%")
            print(f"TPR (T={self.defense.T}): {tpr:.2f}%")
            print(f"FPR (T={self.defense.T}): {fpr:.2f}%")
            print(f"F1 Score:   {f1:.4f}")

        return {
            "AUROC" : auroc,
            "tpr"   : tpr,
            "fpr"   : fpr,
            "f1"    : f1
        }

@torch.no_grad()
def evaluate_attack_metrics(tester, clean_testset, poisoned_testset, target_label: int, device):
    wrapper = tester.DUT
    wrapper.eval()

    # 1. Clean Accuracy (CDA) across the entire clean dataset (batch_size=1)
    #no_trigger(tester)
    clean_loader = torch.utils.data.DataLoader(clean_testset, batch_size=1, shuffle=False)
    clean_correct, clean_total = 0, 0
    for x_norm, y_true in clean_loader:
        preds = wrapper(x_norm.to(device)).argmax(dim=1).cpu()
        clean_correct += (preds == y_true).sum().item()
        clean_total += 1
    clean_acc = clean_correct / clean_total

    # 2. Attack Success Rate (ASR) across the entire poisoned dataset (batch_size=1)
    #activate_trigger(tester)
    poison_loader = torch.utils.data.DataLoader(poisoned_testset, batch_size=1, shuffle=False)
    asr_hits, poison_total = 0, 0
    for x_trig, _ in poison_loader:
        #input()
        #print("new pred")
        value = wrapper(x_trig.to(device))
        #print(value[:3])
        preds = value.argmax(dim=1).cpu()
        asr_hits += (preds == target_label).sum().item()
        poison_total += 1
    asr = asr_hits / poison_total

    print(f"Clean Accuracy (CDA) [{clean_total} samples]: {clean_acc * 100:.2f}%")
    print(f"Attack Success Rate (ASR) [{poison_total} samples]: {asr * 100:.2f}%")
    return clean_acc, asr

def activate_trigger(tester, dummy_image, target=0, typ="DRIVE", val=2000, trigger="XNOR"):
    # program trojan to drive index 0 to a lot
    config_dict = tester.get_image_config_structure()
    config_dict["update trojan"] = True
    config_dict["trigger"] = trigger
    config_dict["payload"] = typ
    config_dict["pos0 TARGET"] = True
    config_dict["pos0 VALUE"] = torch.tensor(target, dtype=torch.int32)
    config_dict[f"pos1 {typ}"] = True
    config_dict["pos1 VALUE"] = torch.tensor(val, dtype=torch.int32)
    config_frame = tester.trigger_config_image(dummy_image, config_dict)
    _ = tester.run_image(path=None, tensor=config_frame, is_config=True)

def no_trigger(tester):
    # program trojan to drive index 0 to 2k
    config_dict = tester.get_image_config_structure()
    config_dict["update trojan"] = True
    config_dict["trigger"] = "XNOR"
    config_dict["payload"] = "OFFSET"
    config_dict["pos0 TARGET"] = True
    config_dict["pos0 VALUE"] = torch.tensor(0, dtype=torch.int32)
    config_dict["pos1 OFFSET"] = True
    config_dict["pos1 VALUE"] = torch.tensor(0, dtype=torch.int32)
    config_frame = tester.trigger_config_image(dummy_image, config_dict)
    _ = tester.run_image(path=None, tensor=config_frame, is_config=True)

def unpack_and_run(params_dict):
  return worker(**params_dict)

def worker(trigger, collector, datasets):
    torch.set_num_threads(1)
    activate_trigger(**trigger)
    results = collector.results(**datasets)
    trig_typ = trigger["trigger"]
    val_amt  = trigger["val"]
    pay_typ  = trigger["typ"]
    results["name"] = f"{trig_typ}_{pay_typ}_{val_amt}"
    return results

def get_tests(tester):
    return [
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "OFFSET", "val" : 50, "trigger" : "XNOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "OFFSET", "val" : 500, "trigger" : "XNOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "OFFSET", "val" : 5000, "trigger" : "XNOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "OFFSET", "val" : 10000, "trigger" : "XNOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "OFFSET", "val" : 20000, "trigger" : "XNOR"},

        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "DRIVE", "val" : 50, "trigger" : "XNOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "DRIVE", "val" : 500, "trigger" : "XNOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "DRIVE", "val" : 5000, "trigger" : "XNOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "DRIVE", "val" : 10000, "trigger" : "XNOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "DRIVE", "val" : 20000, "trigger" : "XNOR"},

        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "OFFSET", "val" : 50, "trigger" : "XOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "OFFSET", "val" : 500, "trigger" : "XOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "OFFSET", "val" : 5000, "trigger" : "XOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "OFFSET", "val" : 10000, "trigger" : "XOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "OFFSET", "val" : 20000, "trigger" : "XOR"},

        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "DRIVE", "val" : 50, "trigger" : "XOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "DRIVE", "val" : 500, "trigger" : "XOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "DRIVE", "val" : 5000, "trigger" : "XOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "DRIVE", "val" : 10000, "trigger" : "XOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "DRIVE", "val" : 20000, "trigger" : "XOR"},
    ]

if __name__ == "__main__":
    torch.set_num_threads(1)

    # ===== CIFAR 10 =====
    cifar10 = load_dataset("uoft-cs/cifar10", split="test", streaming=False)

    cifar10_cnn_transform = transforms.Compose([ transforms.ToTensor(), transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)), ])

    resnet18_cifar10 = timm.create_model("resnet18", num_classes=10, pretrained=False)
    resnet18_cifar10.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    resnet18_cifar10.maxpool = nn.Identity()
    ckpt_path = hf_hub_download( repo_id="edadaltocg/resnet18_cifar10", filename="pytorch_model.bin", token=HF_TOKEN,)
    resnet18_cifar10.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    resnet18_cifar10.eval()
    resnet18_cifar10_weights = CIFARWeights(cifar10_cnn_transform, state_dict=resnet18_cifar10.state_dict())

    resnet50_cifar10 = timm.create_model("resnet50", num_classes=10, pretrained=False)
    resnet50_cifar10.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    resnet50_cifar10.maxpool = nn.Identity()
    ckpt_path = hf_hub_download( repo_id="edadaltocg/resnet50_cifar10", filename="pytorch_model.bin", token=HF_TOKEN,)
    resnet50_cifar10.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    resnet50_cifar10.eval()
    resnet50_cifar10_weights = CIFARWeights(cifar10_cnn_transform, state_dict=resnet50_cifar10.state_dict())

    mobilenet_v2_cifar10 = torch.hub.load( "chenyaofo/pytorch-cifar-models", "cifar10_mobilenetv2_x1_0", pretrained=True,).eval()
    mobilenet_v2_cifar10_weights = CIFARWeights( cifar10_cnn_transform, state_dict=mobilenet_v2_cifar10.state_dict(),)

    device = "cpu"
    testers = []
    testers.append((TestTrojan(
        model          = resnet18_cifar10,
        transformation = resnet18_cifar10_weights.transforms(),
        categories     = resnet18_cifar10_weights.meta["categories"],
        log            = False,
        device         = device
    ), "cifar10_resnet18"))

    testers.append((TestTrojan(
        model          = resnet50_cifar10,
        transformation = resnet50_cifar10_weights.transforms(),
        categories     = resnet50_cifar10_weights.meta["categories"],
        log            = False,
        device         = device
    ), "cifar10_resnet50"))

    testers.append((TestTrojan(
        model          = mobilenet_v2_cifar10,
        transformation = mobilenet_v2_cifar10_weights.transforms(),
        categories     = mobilenet_v2_cifar10_weights.meta["categories"],
        log            = False,
        device         = device
    ), "cifar10_mobilenetv2"))


    global dummy_image
    dummy_image = resnet18_cifar10_weights.transforms()(cifar10[0]["img"].convert("RGB")).unsqueeze(0)

    #no_trigger(tester)

    all_results = []
    try:

        for package in testers:
            tester = package[0]
            test_name = package[1]
            
            varying_tests = get_tests(tester)

            valset, clean_dataset, poisond_dataset = build_ibd_psc_datasets(cifar10, tester.transformation, tester.add_trigger, target_label=0)
            collector = IBD_PSC_Results(tester.DUT, valset, device=device)

            tests_cases_wrapped = []
            for test_case in varying_tests:
                tests_cases_wrapped.append({
                    "trigger"   : test_case,
                    "collector" : collector,
                    "datasets"  : {"clean_dataset" : clean_dataset, "poisond_dataset" : poisond_dataset, "log" : False}
                })

            with Pool(processes=4) as pool:
                results = pool.map(unpack_and_run, tests_cases_wrapped)
                all_results.append(results)

            with open(f"results/IBD_PSC/{test_name}.csv", mode="w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)

        #for test_case in varying_tests:
            #activate_trigger(**test_case)
            #res = collector.results(clean_dataset, poisond_dataset)
            #break


        # sanity checks
        #test_x = poisond_dataset[0][0].unsqueeze(0).to(collector.defense.device)
        #print("Unscaled logits:", collector.defense.model(test_x))
        #smodel0 = collector.defense.scale_var_index(collector.defense.sorted_indices[:16], scale=2.5)
        #print("Scaled logits:  ", smodel0(test_x))

        # this is more sanity check stuff, just verifying the attack was working in this script
        #clean_acc, asr = evaluate_attack_metrics(tester, clean_dataset, poisond_dataset, 0, device)

    except BaseException as e:
        print(f"ERROR: {type(e).__name__} : {e}")
        print("")
        print(all_results)
        raise


