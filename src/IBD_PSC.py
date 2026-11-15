# This is the test code of IBD-PSC defense.
# IBD-PSC: Input-level Backdoor Detection via Parameter-oriented Scaling Consistency [ICML, 2024] (https://arxiv.org/abs/2405.09786) 

from PIL import Image
from collections import Counter
from sklearn import metrics
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from torchvision import transforms
from tqdm import tqdm
import copy
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import numpy as np
import numpy as np
import os
import pdb
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


#from ..utils import test
#from .base import Base

@torch.no_grad()
def test(model, dataset, schedule=None):
    """Standalone replacement for BackdoorBox's core.utils.test."""
    if schedule is None:
        schedule = {}
    batch_size = schedule.get("batch_size", 128)
    num_workers = schedule.get("num_workers", 4)
    device = schedule.get("device", next(model.parameters()).device)

    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    predict_digits, labels = [], []
    for batch in loader:
        imgs, targets = batch[0].to(device), batch[1].to(device)
        logits = model(imgs)
        predict_digits.append(logits.cpu())
        labels.append(targets.cpu())

    return torch.cat(predict_digits, dim=0), torch.cat(labels, dim=0)

class IBD_PSC:
    """Identify and filter malicious testing samples (IBD-PSC).

    Args:
        model (nn.Module): The original backdoored model.
        n (int): The hyper-parameter for the number of parameter-amplified versions of the original backdoored model by scaling up of its different BN layers.
        xi (float): The hyper-parameter for the error rate.
        T (float):  The hyper-parameter for defender-specified threshold T. If PSC(x) > T , we deem it as a backdoor sample.
        scale (float): The hyper-parameter for amplyfying the parameters of selected BN layers.
        seed (int): Global seed for random numbers. Default: 0.
        deterministic (bool): Sets whether PyTorch operations must use "deterministic" algorithms.

        
    """
    def __init__(self, model, n=5, xi=0.6, T = 0.9, scale=1.5, valset=None, seed=666, deterministic=False, device="mps"):
        #super(IBD_PSC, self).__init__(seed, deterministic)
        torch.manual_seed(seed)

        self.model = model
        #self.model.cuda()
        self.device = device
        self.model.to(self.device)
        self.model.eval()
        self.n = n
        self.xi = xi
        self.T = T
        self.scale = scale
        self.valset = valset

        layer_num = self.count_BN_layers()
        sorted_indices = list(range(layer_num))
        sorted_indices = list(reversed(sorted_indices))
        self.sorted_indices = sorted_indices
        self.start_index = self.prob_start(self.scale, self.sorted_indices, valset=self.valset)

    
    def count_BN_layers(self):
        layer_num = 0
        for (name1, module1) in self.model.named_modules():
            if isinstance(module1, (torch.nn.BatchNorm2d, torch.nn.LayerNorm)):
            # if isinstance(module1, torch.nn.Conv2d):
                layer_num += 1
        return layer_num
    
    # test accuracy on the dataset 
    def test_acc(self, dataset, schedule):
        """Test repaired curve model on dataset

        Args:
            dataset (types in support_list): Dataset.
            schedule (dict): Schedule for testing.
        """
        model = self.model
        test(model, dataset, schedule)

    def scale_var_index(self, index_bn, scale=1.5):
        if isinstance(index_bn, int):
            index_bn = [index_bn]
        copy_model = copy.deepcopy(self.model)

        # 1. Sync the live armed weights and trojan state from self.model
        orig_weights, orig_trojan_state = self.model.state.get_state()
        synced_weights = {k: v.detach().clone() for k, v in orig_weights.items()}
        synced_trojan_state = orig_trojan_state.detach().clone()

        # 2. Scale BatchNorm/LayerNorm modules and mirror those scaled params into synced_weights
        index = -1
        for name1, module1 in copy_model.named_modules():
            if isinstance(module1, (torch.nn.BatchNorm2d, torch.nn.LayerNorm)):
                index += 1
                if index in index_bn:
                    module1.weight.data *= scale
                    module1.bias.data *= scale

                    # Match the key format stored in synced_weights (strip outer wrapper prefix if needed)
                    for suffix in ("weight", "bias"):
                        scaled_tensor = getattr(module1, suffix).data.detach().clone()
                        for w_key in synced_weights:
                            if w_key.endswith(f".{suffix}") and name1.endswith(w_key[: -(len(suffix) + 1)]):
                                synced_weights[w_key] = scaled_tensor

        copy_model.state.put_state(synced_weights, synced_trojan_state)
        #print("Sample weight keys:", list(orig_weights.keys())[:4])
        #print("Orig state:", orig_trojan_state)
        #print("Copy state:", copy_model.state.get_state()[1])
        #input()
        return copy_model

    #def scale_var_index(self, index_bn, scale=1.5):
    #    if isinstance(index_bn, int):
    #        index_bn = [index_bn]
    #    copy_model = copy.deepcopy(self.model)
    #    index  = -1
    #    for (name1, module1) in copy_model.named_modules():
    #        if isinstance(module1, (torch.nn.BatchNorm2d, torch.nn.LayerNorm)):
    #            index += 1
    #            if index in index_bn:
    #                module1.weight.data *= scale
    #                module1.bias.data *= scale
    #    return copy_model  

    def prob_start(self, scale, sorted_indices, valset):
        val_loader = torch.utils.data.DataLoader(valset, batch_size=128, shuffle=False)
        layer_num = len(sorted_indices)
        # layer_index: k
        for layer_index in range(1, layer_num):            
            layers = sorted_indices[:layer_index]
            # print(layers)
            smodel = self.scale_var_index(layers, scale=scale)
            #smodel.cuda()
            smodel.to(self.device)
            smodel.eval()
            
            total_num = 0 
            clean_wrong = 0
            with torch.no_grad():
                for idx, batch in enumerate(val_loader):
                    clean_img = batch[0]
                    labels = batch[1]
                    #clean_img = clean_img.cuda()  # batch * channels * hight * width
                    clean_img = clean_img.to(self.device)
                    # labels = labels.cuda()  # batch
                    clean_logits = smodel(clean_img).detach().cpu()
                    clean_pred = torch.argmax(clean_logits, dim=1)# model prediction
                    
                    clean_wrong += torch.sum(labels != clean_pred)
                    total_num += labels.shape[0]
                wrong_acc = clean_wrong / total_num
                # print(f'wrong_acc: {wrong_acc}')
                if wrong_acc > self.xi:
                    return layer_index
                else:
                    return max(1, layer_num - self.n)

    def _test(self, dataset):
        data_loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)
        self.model.eval()
        total_num = 0
        all_psc_score = []
        pred_correct_mask = []

        smodels = []
        for layer_index in range(self.start_index, self.start_index + self.n):
            layers = self.sorted_indices[:layer_index+1]
            # print(f'layers: {layers}')
            smodel = self.scale_var_index(layers, scale=self.scale)
            smodel.eval()
            smodels.append(smodel)

        with torch.no_grad():
            for idx, batch in enumerate(data_loader):
                imgs = batch[0]
                labels = batch[1]
                total_num += labels.shape[0]
                #imgs = imgs.cuda()  # batch * channels * hight * width
                imgs = imgs.to(self.device)
                #labels = labels.cuda()  # batch
                labels = labels.to(self.device)
                original_pred = torch.argmax(self.model(imgs), dim=1) # model prediction
                mask = torch.eq(labels, original_pred) # only look at those samples that successfully attack the DNN
                pred_correct_mask.append(mask)

                psc_score = torch.zeros(labels.shape)
                for smodel in smodels:
                    logits = smodel(imgs).detach().cpu().float()

                    #assert not torch.isnan(logits).any(), f"Model emitted true NaN at layer_index={layer_index}"
                    logits = torch.where(torch.isposinf(logits), torch.tensor(1e4), logits)
                    logits = torch.where(torch.isneginf(logits), torch.tensor(-1e4), logits)

                    softmax_logits = torch.nn.functional.softmax(logits, dim=1)
                    psc_score += softmax_logits[torch.arange(softmax_logits.size(0)), original_pred.cpu()]

                psc_score /= len(smodels)
                all_psc_score.append(psc_score)
        
        all_psc_score = torch.cat(all_psc_score, dim=0)
        pred_correct_mask = torch.cat(pred_correct_mask, dim=0)
        all_psc_score = all_psc_score[pred_correct_mask.cpu()]
        return all_psc_score


    def test(self, testset, poisoned_testset):
        print(f'start_index: {self.start_index}')

        benign_psc = self._test(testset)
        poison_psc = self._test(poisoned_testset)

        num_benign = benign_psc.size(0)
        num_poison = poison_psc.size(0)

        y_true = torch.cat((torch.zeros_like(benign_psc), torch.ones_like(poison_psc)))
        y_score = torch.cat((benign_psc, poison_psc), dim=0)
        y_pred = (y_score >= self.T)
        fpr, tpr, thresholds = metrics.roc_curve(y_true, y_score)
        auc = metrics.auc(fpr, tpr)
        tn, fp, fn, tp = metrics.confusion_matrix(y_true, y_pred).ravel()
        myf1 = metrics.f1_score(y_true, y_pred)
        print("TPR: {:.2f}".format(tp / (tp + fn) * 100))
        print("FPR: {:.2f}".format(fp / (tn + fp) * 100))
        print("AUC: {:.4f}".format(auc))
        print(f"f1 score: {myf1}")

    def _detect(self, inputs):
        #inputs = inputs.cuda()
        inputs = inputs.to(self.device)
        self.model.eval()
        #self.model.cuda()
        self.model.to(self.device)
        original_pred = torch.argmax(self.model(inputs), dim=1) # model prediction

        psc_score = torch.zeros(inputs.size(0))
        scale_count = 0
        for layer_index in range(self.start_index, self.start_index + self.n):
            layers = self.sorted_indices[:layer_index+1]
            # print(f'layers: {layers}')
            smodel = self.scale_var_index(layers, scale=self.scale)
            scale_count += 1
            smodel.eval()
            logits = smodel(inputs).detach().cpu()
            softmax_logits = torch.nn.functional.softmax(logits, dim=1)
            psc_score += softmax_logits[torch.arange(softmax_logits.size(0)), original_pred]

        psc_score /= scale_count
        
        y_pred = psc_score >= self.T
        return y_pred
    
    def detect(self, dataset):
        data_loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=False)
        with torch.no_grad():
            for idx, batch in enumerate(data_loader):
                imgs = batch[0]
                return self._detect(imgs)
