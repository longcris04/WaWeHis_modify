import argparse
import os
import time
import numpy as np
import math
import random
import cv2
from tqdm import tqdm
from PIL import Image
import torch
import csv
import pandas as pd
from tool.GenDataset import make_data_loader
# from network.sync_batchnorm.replicate import patch_replication_callback  # Not needed for single GPU
from network.deeplab import *
# from network.UNet import UNet  # Not used
from tool.loss import SegmentationLosses, KDLoss, PKT, HintLoss, Correlation, RKDLoss, AT
from tool.lr_scheduler import LR_Scheduler, CosineAnnealingWarmRestarts
from tool.saver import Saver
from tool.summaries import TensorboardSummary
from tool.metrics import Evaluator
import ml_collections
import segmentation_models_pytorch as smp
from collections import defaultdict
from scipy import stats
from torchvision import transforms
import timm

def get_CTranS_config():
    config = ml_collections.ConfigDict()
    config.transformer = ml_collections.ConfigDict()
    config.KV_size = 960  # KV_size = Q1 + Q2 + Q3 + Q4
    config.transformer.num_heads  = 8
    config.transformer.num_layers = 8
    config.expand_ratio           = 16  # MLP channel dimension expand ratio
    config.transformer.embeddings_dropout_rate = 0.1
    config.transformer.attention_dropout_rate = 0.1
    config.transformer.dropout_rate = 0
    config.patch_sizes = [16,8,4,2]
    config.base_channel = 64 # base channel of U-Net
    config.n_classes = 1
    return config

def get_base_config():
    config = ml_collections.ConfigDict()
    config.patches = ml_collections.ConfigDict({'size': (16, 16)})
    config.hidden_size = 768
    config.transformer = ml_collections.ConfigDict()
    config.transformer.mlp_dim = 3072
    config.transformer.num_heads = 12
    config.transformer.num_layers = 12
    config.transformer.attention_dropout_rate = 0.0
    config.transformer.dropout_rate = 0.1

    config.classifier = 'seg'
    config.patch_size = 16

    config.decoder_channels = (256, 128, 64, 16)
    config.n_classes = 4
    config.activation = 'softmax'
    return config

def get_TFCNs_config():
    config = get_base_config()
    config.patches.grid = (16, 16)
    config.resnet = ml_collections.ConfigDict()
    config.resnet.num_layers = (3, 4, 9)
    config.resnet.width_factor = 1

    config.decoder_channels = (256, 128, 64, 16)
    config.skip_channels = [512, 256, 64, 16]
    config.n_classes = 4
    config.n_skip = 3
    config.activation = 'softmax'

    return config

def voting(outputs_main, outputs_aux1, outputs_aux2, mask, ignore_index=255):
    n = outputs_main.shape[0]
    # e = math.sqrt(ep)
    loss_main = F.cross_entropy(
        outputs_main, mask.long(), ignore_index=ignore_index, reduction='none').view(n, -1)
    hard_aux1 = torch.argmax(outputs_aux1, dim=1).view(n, -1)
    hard_aux2 = torch.argmax(outputs_aux2, dim=1).view(n, -1)
    loss_select = 0
    for i in range(n):
        aux1_sample = hard_aux1[i]
        aux2_sample = hard_aux2[i]
        loss_sample = loss_main[i]
        agree_aux = (aux1_sample == aux2_sample)
        disagree_aux = (aux1_sample != aux2_sample)
        loss_select += 2*torch.sum(loss_sample[agree_aux]) + 0.5*torch.sum(loss_sample[disagree_aux])
        # loss_select += math.exp(-e)*torch.sum(loss_sample[agree_aux]) + (1 / math.exp(-e))*torch.sum(loss_sample[disagree_aux])
        # loss_select += math.pow(2, e)*torch.sum(loss_sample[agree_aux]) + (1 / math.pow(2, e))*torch.sum(loss_sample[disagree_aux])

    return loss_select / (n*loss_main.shape[1])

def joint_optimization(outputs_main, outputs_aux1, outputs_aux2, mask, kd_weight, kd_T, vote_weight, ignore_index=255):
    kd_loss = HintLoss()
    avg_aux = (outputs_aux1 + outputs_aux2) / 2

    L_kd1 = kd_loss(outputs_main.permute(0, 2, 3, 1).reshape(-1, 4),
                    outputs_aux1.permute(0, 2, 3, 1).reshape(-1, 4))
    L_kd2 = kd_loss(outputs_main.permute(0, 2, 3, 1).reshape(-1, 4),
                    outputs_aux2.permute(0, 2, 3, 1).reshape(-1, 4))
    L_kd3 = kd_loss(outputs_main.permute(0, 2, 3, 1).reshape(-1, 4),
                    avg_aux.permute(0, 2, 3, 1).reshape(-1, 4))
    L_kd = (L_kd1 + L_kd2 + L_kd3) / 3
    L_vote = voting(outputs_main, outputs_aux1, outputs_aux2, mask, ignore_index=ignore_index)
    L = vote_weight * L_vote + kd_weight * L_kd
    return L

class Trainer(object):
    def __init__(self, args):
        self.args = args
        self.gama = 1.0
        
        # Set specific GPU device
        self.device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
        torch.cuda.set_device(self.device)
        print(f"Using device: {self.device}")
        
        # Define
        self.saver = Saver(args)
        self.summary = TensorboardSummary('logs')
        self.writer = self.summary.create_summary()
        kwargs = {'num_workers': args.workers, 'pin_memory': False}
        self.train_loader, self.val_loader, self.test_loader = make_data_loader(args, **kwargs)
        self.nclass = args.n_class
        model = smp.PSPNet(encoder_name='timm-resnest200e', encoder_weights='imagenet', in_channels=3, classes=self.nclass)
        lr = args.lr
        optimizer = torch.optim.SGD(params=model.parameters(), lr=lr, momentum=args.momentum,
                                    weight_decay=args.weight_decay)
        # Set ignore_index based on dataset - LUAD/BCSS/ZJCH use 4 as ignore class
        self.ignore_idx = 4 if args.dataset in ['luad', 'bcss', 'zjch'] else 3 if args.dataset in ['wsss', 'w4l'] else 0 if args.dataset == 'gcss' else 255
        self.criterion = SegmentationLosses(weight=None, cuda=args.cuda, ignore_index=self.ignore_idx).build_loss(mode=args.loss_type)
        self.model, self.optimizer = model, optimizer
        self.evaluator = Evaluator(self.nclass)
        self.scheduler = LR_Scheduler(args.lr_scheduler, args.lr, args.epochs, len(self.train_loader))

        # Using cuda - single GPU
        self.model = self.model.to(self.device)
        # Resuming checkpoint
        self.best_pred = 0.0
        if args.resume is not None:
            if not os.path.isfile(args.resume):
                raise RuntimeError("=> no checkpoint found at '{}'" .format(args.resume))
            checkpoint = torch.load(args.resume, map_location=self.device)
            if not args.cuda:
                W = checkpoint['state_dict']
                if not args.ft:
                    del W['decoder.last_conv.8.weight']
                    del W['decoder.last_conv.8.bias']
                self.model.load_state_dict(W, strict=False)
            else:
                # Remove 'module.' prefix if present (from DataParallel)
                state_dict = checkpoint['state_dict']
                new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                self.model.load_state_dict(new_state_dict, strict=False)
            if args.ft:
                self.optimizer.load_state_dict(checkpoint['optimizer'])
            print("=> loaded checkpoint '{}' ".format(args.resume))

    def training(self, epoch):
        train_loss = 0.0
        self.model.train()
        tbar = tqdm(self.train_loader)
        num_img_tr = len(self.train_loader)
        for i, sample in enumerate(tbar):
            image, target, target_a, target_b = sample['image'], sample['label'], sample['label_a'], sample['label_b']
            image_small = F.interpolate(image, scale_factor=0.75, mode='bilinear',
                                        align_corners=True,
                                        recompute_scale_factor=True)
            image_big = F.interpolate(image, scale_factor=1.25, mode='bilinear',
                                      align_corners=True,
                                      recompute_scale_factor=True)
            if self.args.cuda:
                image, target, target_a, target_b = image.to(self.device), target.to(self.device), target_a.to(self.device), target_b.to(self.device)
                image_small, image_big = image_small.to(self.device), image_big.to(self.device)
            
            # Debug: Check for invalid target values on first batch
            if i == 0 and epoch == 0:
                unique_vals = torch.unique(target)
                print(f"Debug: Unique target values: {unique_vals.tolist()}")
                print(f"Debug: Model output classes: {self.nclass}, ignore_index: {self.ignore_idx}")
                # exit(0)
            
            self.scheduler(self.optimizer, i, epoch, self.best_pred)

            self.optimizer.zero_grad()

            output = self.model(image)
            output2 = self.model(image_small)
            output3 = self.model(image_big)
            output2 = F.interpolate(output2, size=(224,224), mode='bilinear', align_corners=True)
            output3 = F.interpolate(output3, size=(224,224), mode='bilinear', align_corners=True)
            
            # Add 5th channel for background class for datasets that need it
            # LUAD/BCSS/ZJCH: 4 tissue classes + class 4 (background/ignore)
            # WSSS/W4L: 3 classes + class 3 (background/ignore)
            # if self.args.dataset in ['luad', 'bcss', 'zjch']:
            #     one = torch.ones((output.shape[0], 1, 224, 224)).to(self.device)
            #     # Add a channel with high values for pixels that are background (class 4)
            #     output = torch.cat([output, (100 * one * (target == 4).unsqueeze(dim=1))], dim=1)
            #     output2 = torch.cat([output2, (100 * one * (target == 4).unsqueeze(dim=1))], dim=1)
            #     output3 = torch.cat([output3, (100 * one * (target == 4).unsqueeze(dim=1))], dim=1)
            # elif self.args.dataset in ['wsss', 'w4l']:
            #     one = torch.ones((output.shape[0], 1, 224, 224)).to(self.device)
            #     output = torch.cat([output, (100 * one * (target == 3).unsqueeze(dim=1))], dim=1)
            #     output2 = torch.cat([output2, (100 * one * (target == 3).unsqueeze(dim=1))], dim=1)
            #     output3 = torch.cat([output3, (100 * one * (target == 3).unsqueeze(dim=1))], dim=1)

            # print(f"output shape: {output.shape}, target shape: {target.shape}, target unique values: {torch.unique(target).tolist()}")
            # print(f"output min,max,mean: {output.min().item()},{output.max().item()},{output.mean().item()}")
            # exit(0)

            loss_o = self.criterion(output, target, self.gama)
            # exit(0)
            loss_kd = joint_optimization(output, output2, output3, target, kd_weight=0.1, kd_T=30, vote_weight=0, ignore_index=self.ignore_idx)
            loss = loss_o + loss_kd
            loss.backward()
            self.optimizer.step()
            train_loss += loss.item()
            tbar.set_description('Train loss: %.3f' % (train_loss / (i + 1)))
            self.writer.add_scalar('train/total_loss_iter', loss.item(), i + num_img_tr * epoch)

            # if i == 10:
            #     break

        self.writer.add_scalar('train/total_loss_epoch', train_loss, epoch)
        print('[Epoch: %d, numImages: %5d]' % (epoch, i * self.args.batch_size + image.data.shape[0]))
        print('Loss: %.3f' % train_loss)
        # if (epoch + 1) % 3 == 0:
        # self.gama = self.gama * 0.95

    def validation(self, epoch):
        time.sleep(0.003)
        self.model.eval()
        self.evaluator.reset()
        tbar = tqdm(self.val_loader, desc='\r')
        test_loss = 0.0
        for i, sample in enumerate(tbar):
            image, target = sample[0]['image'], sample[0]['label']
            if self.args.cuda:
                image, target = image.to(self.device), target.to(self.device)
                # print(image.shape, target.shape)
            with torch.no_grad():
                output = self.model(image)
            pred = output.data.cpu().numpy()
            # pred = output[0].data.cpu().numpy()
            target = target.cpu().numpy()
            pred = np.argmax(pred, axis=1)
            ## cls 4 is exclude
            # pred[target==4]=4
            if self.args.dataset == 'wsss' or self.args.dataset == 'w4l':
                pred[target==3]=3
            elif self.args.dataset == 'bcss' or self.args.dataset == 'luad' or self.args.dataset == 'zjch':
                pred[target==4]=4
            elif self.args.dataset == 'gcss':
                pred[target == 0] = 0
            # pred[target==3]=3
            self.evaluator.add_batch(target, pred)

        # Fast test during the training (Validation)
        Acc = self.evaluator.Pixel_Accuracy()
        Acc_class = self.evaluator.Pixel_Accuracy_Class()
        mIoU = self.evaluator.Mean_Intersection_over_Union()
        ious = self.evaluator.Intersection_over_Union()
        FWIoU = self.evaluator.Frequency_Weighted_Intersection_over_Union()
        mDice = self.evaluator.Mean_Dice_Similarity_Coefficient()
        dices = self.evaluator.Dice_Similarity_Coefficient()
        self.writer.add_scalar('val/total_loss_epoch', test_loss, epoch)
        self.writer.add_scalar('val/mIoU', mIoU, epoch)
        self.writer.add_scalar('val/Acc', Acc, epoch)
        self.writer.add_scalar('val/Acc_class', Acc_class, epoch)
        self.writer.add_scalar('val/fwIoU', FWIoU, epoch)
        self.writer.add_scalar('val/mDice', mDice, epoch)
        print('Validation:')
        print('[Epoch: %d, numImages: %5d]' % (epoch, i * self.args.batch_size + image.data.shape[0]))
        print("Acc:{}, Acc_class:{}, mIoU:{}, fwIoU: {}, mDice: {}".format(Acc, Acc_class, mIoU, FWIoU, mDice))
        print('Loss: %.3f' % test_loss)
        print('IoUs: ', ious)
        print('Dices: ', dices)
        
        # Save validation results to CSV
        os.makedirs('result', exist_ok=True)
        csv_path = os.path.join('result', f'validation_epoch{epoch}_{self.args.dataset}_{self.args.backbone}.csv')
        with open(csv_path, 'w', newline='') as csvfile:
            fieldnames = [''] + [f'iou_{i}' for i in range(len(ious))] + ['miou'] + [f'dice_{i}' for i in range(len(dices))] + ['mdice']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            row_data = {'': f'epoch{epoch}'}
            for i, iou in enumerate(ious):
                row_data[f'iou_{i}'] = f'{iou:.4f}'
            row_data['miou'] = f'{mIoU:.4f}'
            for i, dice in enumerate(dices):
                row_data[f'dice_{i}'] = f'{dice:.4f}'
            row_data['mdice'] = f'{mDice:.4f}'
            writer.writerow(row_data)
        print(f'Validation results saved to {csv_path}')

        if mIoU > self.best_pred:
            self.best_pred = mIoU
            self.saver.save_checkpoint({
                'state_dict': self.model.state_dict(),
                'optimizer': self.optimizer.state_dict()
            }, 'stage2_checkpoint_trained_on_'+self.args.dataset+self.args.backbone+self.args.loss_type+'.pth')
    def load_the_best_checkpoint(self):
        checkpoint_path = os.path.join(self.args.savepath, 'stage2_checkpoint_trained_on_'+self.args.dataset+self.args.backbone+self.args.loss_type+'.pth')
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        # checkpoint = torch.load(r'E:\code\WSSS-Tissue-main\WSSS-Tissue-main\checkpoints\stage2_checkpoint_trained_on_luadpistoseg_ce.pth', map_location=self.device)
        # Remove 'module.' prefix if present (from DataParallel)
        state_dict = checkpoint['state_dict']
        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        self.model.load_state_dict(new_state_dict, strict=False)
    def test(self, epoch, Is_GM):
        self.load_the_best_checkpoint()
        self.model.eval()
        self.evaluator.reset()
        tbar = tqdm(self.test_loader, desc='\r')
        test_loss = 0.0
        for i, sample in enumerate(tbar):
            image, target = sample[0]['image'], sample[0]['label']
            # print(target.shape)
            # print(sample)
            image_name = sample[-1][0].split('/')[-1].replace('.png', '')
            # print(image_name, "----")
            # print(image_name)
            if self.args.cuda:
                image, target = image.to(self.device), target.to(self.device)
            with torch.no_grad():
                output = self.model(image)
                if Is_GM:
                    output = self.model(image)
                    # print(output.shape)
                    _,y_cls = self.model_stage1.forward_cam(image)
                    y_cls = y_cls.cpu().data
                    # y_cls = y_cls.cpu().data
                    # print(y_cls)
                    pred_cls = (y_cls > 0.1)
            pred = output.data.cpu().numpy()
            # pred = output[0].data.cpu().numpy()
            # print(pred.shape)
            if Is_GM:
                pred = pred*(pred_cls.unsqueeze(dim=2).unsqueeze(dim=3).numpy())
            target = target.cpu().numpy()
            pred = np.argmax(pred, axis=1)
            # print(pred)
            ## cls 4 is exclude
            # pred[target==4]=4
            if self.args.dataset == 'wsss' or self.args.dataset == 'w4l':
                pred[target==3]=3
            elif self.args.dataset == 'bcss' or self.args.dataset == 'luad' or self.args.dataset == 'zjch':
                pred[target==4]=4
            elif self.args.dataset == 'gcss':
                pred[target==0]=0
            self.evaluator.add_batch(target, pred)

        Acc = self.evaluator.Pixel_Accuracy()
        Acc_class = self.evaluator.Pixel_Accuracy_Class()
        mIoU = self.evaluator.Mean_Intersection_over_Union()
        ious = self.evaluator.Intersection_over_Union()
        FWIoU = self.evaluator.Frequency_Weighted_Intersection_over_Union()
        mDice = self.evaluator.Mean_Dice_Similarity_Coefficient()
        dices = self.evaluator.Dice_Similarity_Coefficient()
        self.writer.add_scalar('val/total_loss_epoch', test_loss, epoch)
        self.writer.add_scalar('val/mIoU', mIoU, epoch)
        self.writer.add_scalar('val/Acc', Acc, epoch)
        self.writer.add_scalar('val/Acc_class', Acc_class, epoch)
        self.writer.add_scalar('val/fwIoU', FWIoU, epoch)
        self.writer.add_scalar('val/DSC', mDice, epoch)
        print('Test:')
        print('[numImages: %5d]' % (i * self.args.batch_size + image.data.shape[0]))
        print("Acc:{}, Acc_class:{}, mIoU:{}, fwIoU: {}, mDice: {}".format(Acc, Acc_class, mIoU, FWIoU, mDice))
        print('Loss: %.3f' % test_loss)
        print('IoUs: ', ious)
        print('Dices: ', dices)
        
        # Create result directory if it doesn't exist
        if not os.path.exists(self.args.csv_dir):
            os.makedirs(self.args.csv_dir)

        csv_path = os.path.join(self.args.csv_dir, f'stage2_test_results_on_{self.args.dataset}.csv')

        # Read existing CSV or create new one
        if os.path.exists(csv_path):
            result_df = pd.read_csv(csv_path, index_col=False)
        else:
            result_df = pd.DataFrame(columns=['iou_0', 'iou_1', 'iou_2', 'iou_3', 'miou',
                                              'dice_0', 'dice_1', 'dice_2', 'dice_3', 'mdice'])

        # Handle variable number of classes
        iou_dict = {}
        dice_dict = {}
        for i in range(len(ious)):
            iou_dict[f'iou_{i}'] = [ious[i]]
            dice_dict[f'dice_{i}'] = [dices[i]]
        
        new_row = pd.DataFrame({
            **iou_dict,
            'miou': [mIoU],
            **dice_dict,
            'mdice': [mDice]
        })

        # Append to dataframe
        result_df = pd.concat([result_df, new_row], ignore_index=True)
        
        # Save to CSV
        result_df.to_csv(csv_path, index=False)
        print(f"\nTest results saved to: {csv_path}")

def main():
    parser = argparse.ArgumentParser(description="WSSS Stage2")
    parser.add_argument("--csv_dir", default='./result/', type=str)
    parser.add_argument("--gpu_id", default='0', type=str)
    parser.add_argument('--backbone', type=str, default='wavecam')
    parser.add_argument('--out-stride', type=int, default=16)
    parser.add_argument('--Is_GM', type=bool, default=False, help='Enable the Gate mechanism in test phase')
    parser.add_argument('--dataroot', type=str, default='/mnt/disk1/backup_user/22long.nh/WaWeHis/datasets/BCSS-WSSS')
    parser.add_argument('--dataset', type=str, default='bcss')
    parser.add_argument('--savepath', type=str, default='./checkpoints/')
    parser.add_argument('--workers', type=int, default=1, metavar='N')
    parser.add_argument('--sync-bn', type=bool, default=None)
    parser.add_argument('--freeze-bn', type=bool, default=False)
    parser.add_argument('--loss-type', type=str, default='ce', choices=['ce', 'focal'])
    parser.add_argument('--n_class', type=int, default=4)
    # training hyper params
    parser.add_argument('--epochs', type=int, default=10, metavar='N')
    parser.add_argument('--batch-size', type=int, default=32, metavar='N')
    # optimizer params
    parser.add_argument('--lr', type=float, default=1e-2, metavar='LR')
    parser.add_argument('--lr-scheduler', type=str, default='poly',choices=['poly', 'step', 'cos'])
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M')
    parser.add_argument('--weight-decay', type=float, default=5e-4, metavar='M')
    parser.add_argument('--nesterov', action='store_true', default=True)
    # cuda, seed and logging
    parser.add_argument('--no-cuda', action='store_true', default=False)
    parser.add_argument('--gpu-ids', type=str, default='0')
    parser.add_argument('--seed', type=int, default=1, metavar='S')
    # checking point
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--checkname', type=str, default='deeplab-resnet')
    parser.add_argument('--ft', action='store_true', default=False)
    parser.add_argument('--eval-interval', type=int, default=1)

    parser.add_argument('--vit_patches_size', type=int,
                        default=16, help='vit_patches_size, default is 16')
    parser.add_argument('--vit_name', type=str,
                        default='R50-ViT-B_16', help='select one vit model')
    parser.add_argument('--img_size', type=int,
                        default=224, help='input patch size of network input')
    args = parser.parse_args()
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    
    
    if not os.path.exists(args.savepath):
        os.makedirs(args.savepath)
    if not os.path.exists(args.csv_dir):
        os.makedirs(args.csv_dir)
        
    # Single GPU training
    if args.sync_bn is None:
        args.sync_bn = False
    print(args)
    trainer = Trainer(args)
    
    # Training loop - can be commented out to run test only
    for epoch in range(trainer.args.epochs):
        # pass
        trainer.training(epoch)
        trainer.validation(epoch)
    
    # Test phase - uses the best checkpoint saved during training
    # If training is skipped, this will load the existing best checkpoint
    final_epoch = trainer.args.epochs - 1  # Default to last epoch
    try:
        final_epoch = epoch  # Use actual epoch if training ran
    except NameError:
        pass  # Training was skipped, use default
    
    trainer.test(final_epoch, args.Is_GM)
    trainer.writer.close()

if __name__ == "__main__":
    # torch.cuda.empty_cache()
    main()
