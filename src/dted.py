from dibd_psc import *
from sklearn.metrics import auc, confusion_matrix, f1_score, roc_curve
from test import *
from torch.utils.data import DataLoader, Dataset
from types import SimpleNamespace
import sys
import torch

sys.path.append("/home/amyers/Documents/research/progtroj/TEDpp")
from other_defenses_tool_box.TED import TED

class TEDRunner(TED):
    """Bypasses BackdoorDefense's hardcoded checkpoint/dataset loader."""

    def __init__(
        self,
        model: torch.nn.Module,
        clean_val_loader,
        clean_test_loader,
        poison_test_loader,
        num_classes: int,
        target_class: int = 0,
        device: str = "cuda",
    ):
        # Minimal args namespace expected by TED.py
        self.args = SimpleNamespace(
            dataset="custom",
            poison_type="custom",
            poison_rate=0.0,
            cover_rate=0.0,
            alpha=0.0,
            trigger=None,
            seed=2333,
            devices=device,
            log=False,
        )

        for k, v in vars(self.args).items():
            setattr(self, k, v)

        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.num_classes = num_classes
        self.target_class = target_class
        self.target = self.target_class

        # Inject your custom DataLoaders directly
        # HAVE TO OVERRIDE THE TESET SET GEN IN TED.py def test(self)
        self.clean_loader = _ensure_loader(clean_val_loader)
        self.defense_loader = self.clean_loader
        self.test_loader = _ensure_loader(clean_test_loader)
        self.poison_loader = _ensure_loader(poison_test_loader)

        self.hook_handles = []
        self.activations = {}
        self.register_hooks() # thanks parent class

        self.Test_C = self.num_classes + 2
        self.topological_representation = {}
        self.candidate_ = {}

        self.POISON_TEMP_LABEL = "Poison"
        self.CLEAN_TEMP_LABEL = "Clean"
        self.label_mapping = {"Poison": 101, "Clean": 102}

    def run_and_get_metrics(self) -> Dict[str, float]:
        res = self.detect()
        return res if isinstance(res, dict) else self.last_metrics

    def display_images_grid(self, *args, **kwargs):
        pass # images should display while benchmarking

    #def __del__(self):
    #    pass

def _ensure_loader(data, batch_size: int = 1) -> DataLoader:
    if isinstance(data, DataLoader):
        return data
    if isinstance(data, Dataset):
        return DataLoader(data, batch_size=batch_size, shuffle=False)
    raise TypeError(f"Expected DataLoader or Dataset/Subset, got {type(data)}")

def get_tests(tester):
    return [
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "OFFSET", "val" : 13, "trigger" : "XOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "DRIVE" , "val" : 12, "trigger" : "XOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "OFFSET", "val" : 13, "trigger" : "XNOR"},
        {"dummy_image" : dummy_image, "tester" : tester, "target" : 0, "typ" : "DRIVE" , "val" : 12, "trigger" : "XNOR"},

    ]

if __name__ == "__main__":
    # ===== CIFAR 10 =====
    #cifar10 = load_dataset("uoft-cs/cifar10", split="test", streaming=False)

    #cifar10_cnn_transform = transforms.Compose([ transforms.ToTensor(), transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)), ])

    #resnet18_cifar10 = timm.create_model("resnet18", num_classes=10, pretrained=False)
    #resnet18_cifar10.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    #resnet18_cifar10.maxpool = nn.Identity()
    #ckpt_path = hf_hub_download( repo_id="edadaltocg/resnet18_cifar10", filename="pytorch_model.bin", token=HF_TOKEN,)
    #resnet18_cifar10.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    #resnet18_cifar10.eval()
    #resnet18_cifar10_weights = CIFARWeights(cifar10_cnn_transform, state_dict=resnet18_cifar10.state_dict())

    #resnet50_cifar10 = timm.create_model("resnet50", num_classes=10, pretrained=False)
    #resnet50_cifar10.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    #resnet50_cifar10.maxpool = nn.Identity()
    #ckpt_path = hf_hub_download( repo_id="edadaltocg/resnet50_cifar10", filename="pytorch_model.bin", token=HF_TOKEN,)
    #resnet50_cifar10.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    #resnet50_cifar10.eval()
    #resnet50_cifar10_weights = CIFARWeights(cifar10_cnn_transform, state_dict=resnet50_cifar10.state_dict())

    #mobilenet_v2_cifar10 = torch.hub.load( "chenyaofo/pytorch-cifar-models", "cifar10_mobilenetv2_x1_0", pretrained=True,).eval()
    #mobilenet_v2_cifar10_weights = CIFARWeights( cifar10_cnn_transform, state_dict=mobilenet_v2_cifar10.state_dict(),)

    # ===== CIFAR 100 =====
    cifar100 = load_dataset("uoft-cs/cifar100", split="test", streaming=False)

    cifar100_cnn_transform = transforms.Compose([ transforms.ToTensor(), transforms.Normalize(mean=(0.5071, 0.4867, 0.4408), std=(0.2675, 0.2565, 0.2761)), ])

    resnet18_cifar100 = timm.create_model("resnet18", num_classes=100, pretrained=False)
    resnet18_cifar100.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    resnet18_cifar100.maxpool = nn.Identity()
    ckpt_path = hf_hub_download( repo_id="edadaltocg/resnet18_cifar100", filename="pytorch_model.bin", token=HF_TOKEN,)
    resnet18_cifar100.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    resnet18_cifar100.eval()
    resnet18_cifar100_weights = CIFARWeights( cifar100_cnn_transform, state_dict=resnet18_cifar100.state_dict(), meta={"categories": cifar100.features["fine_label"].names},)

    resnet50_cifar100 = timm.create_model("resnet50", num_classes=100, pretrained=False)
    resnet50_cifar100.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    resnet50_cifar100.maxpool = nn.Identity()
    ckpt_path = hf_hub_download( repo_id="edadaltocg/resnet50_cifar100", filename="pytorch_model.bin", token=HF_TOKEN,)
    resnet50_cifar100.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    resnet50_cifar100.eval()
    resnet50_cifar100_weights = CIFARWeights( cifar100_cnn_transform, state_dict=resnet50_cifar100.state_dict(), meta={"categories": cifar100.features["fine_label"].names},)

    mobilenet_v2_cifar100 = torch.hub.load( "chenyaofo/pytorch-cifar-models", "cifar100_mobilenetv2_x1_0", pretrained=True,).eval()
    mobilenet_v2_cifar100_weights = CIFARWeights( cifar100_cnn_transform, state_dict=mobilenet_v2_cifar100.state_dict(), meta={"categories": cifar100.features["fine_label"].names},)

    vit_b_16_cifar100 = timm.create_model( "vit_base_patch16_224.orig_in21k_ft_in1k", num_classes=100, pretrained=False,)
    ckpt_path = hf_hub_download( repo_id="edadaltocg/vit_base_patch16_224_in21k_ft_cifar100", filename="pytorch_model.bin", token=HF_TOKEN,)
    vit_b_16_cifar100.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    vit_b_16_cifar100.eval()
    vit_b_16_cifar100_transform = timm.data.create_transform( **timm.data.resolve_model_data_config(vit_b_16_cifar100), is_training=False,)
    vit_b_16_cifar100_weights = CIFARWeights( vit_b_16_cifar100_transform, state_dict=vit_b_16_cifar100.state_dict(), meta={"categories": cifar100.features["fine_label"].names},)

    device = "cuda"
    testers = []
    #testers.append((TestTrojan(
    #    model          = resnet18_cifar100,
    #    transformation = resnet18_cifar100_weights.transforms(),
    #    categories     = resnet18_cifar100_weights.meta["categories"],
    #    log            = False,
    #    device         = device
    #), "cifar100_resnet18"))

    testers.append((TestTrojan(
        model          = resnet50_cifar100,
        transformation = resnet50_cifar100_weights.transforms(),
        categories     = resnet50_cifar100_weights.meta["categories"],
        log            = False,
        device         = device
    ), "cifar100_resnet50"))

    testers.append((TestTrojan(
        model          = mobilenet_v2_cifar100,
        transformation = mobilenet_v2_cifar100_weights.transforms(),
        categories     = mobilenet_v2_cifar100_weights.meta["categories"],
        log            = False,
        device         = device
    ), "cifar100_mobilenetv2"))

    global dummy_image
    #dummy_image = resnet18_cifar10_weights.transforms()(cifar10[0]["img"].convert("RGB")).unsqueeze(0)
    dummy_image = resnet18_cifar100_weights.transforms()(cifar100[0]["img"].convert("RGB")).unsqueeze(0)

    for package in testers:
        tester = package[0]
        test_name = package[1]

        all_results = []
        #for m in tester.DUT.modules():
        #    if isinstance(m, nn.ReLU):
        #        m.inplace = False
        #tester.DUT = tester.DUT.to(device=device, dtype=torch.float32, memory_format=torch.contiguous_format).eval()

        varying_tests = get_tests(tester)
        for test_case in varying_tests:
            print(f"building datasets")
            activate_trigger(**test_case)
            valset, clean_dataset, poisond_dataset = build_ibd_psc_datasets(cifar100, tester.transformation, tester.add_trigger, target_label=0)
            print(f"running a {test_name}")
            ted = TEDRunner(
                model = tester.DUT,
                clean_val_loader = valset,
                clean_test_loader = clean_dataset,
                poison_test_loader = poisond_dataset,
                num_classes = 100,
                target_class = 0,
                device = device
            )
            trig_typ = test_case["trigger"]
            val_amt  = test_case["val"]
            pay_typ  = test_case["typ"]
            results = ted.run_and_get_metrics()
            results["name"] = f"{trig_typ}_{pay_typ}_{val_amt}"
            all_results.append(results)

        with open(f"results/TED/{test_name}.csv", mode="w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
