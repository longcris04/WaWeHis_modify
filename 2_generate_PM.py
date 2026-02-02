import os
import torch
import argparse
import importlib
from torch.backends import cudnn
cudnn.enabled = True
from tool.infer_fun import create_pseudo_mask

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", default='0', type=str)
    parser.add_argument("--weights", default='./checkpoints/stage1_checkpoint_trained_on_bcss_res38d_wavecam.pth', type=str)
    parser.add_argument("--network", default="network.resnet38_cls", type=str)
    parser.add_argument("--dataroot", default="/mnt/disk1/backup_user/22long.nh/WaWeHis/datasets/BCSS-WSSS", type=str)
    parser.add_argument("--dataset", default="bcss", type=str)
    parser.add_argument("--num_workers", default=1, type=int)
    parser.add_argument("--n_class", default=4, type=int)

    args = parser.parse_args()
    print(args)
    
    # Set specific GPU device
    device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
    torch.cuda.set_device(device)
    print(f"Using device: {device}")
    
    if args.dataset == 'luad':
        palette = [0]*15
        palette[0:3] = [205,51,51]
        palette[3:6] = [0,255,0]
        palette[6:9] = [65,105,225]
        palette[9:12] = [255,165,0]
        palette[12:15] = [255, 255, 255]
    elif args.dataset == 'bcss':
        palette = [0]*15
        palette[0:3] = [255, 0, 0]
        palette[3:6] = [0,255,0]
        palette[6:9] = [0,0,255]
        palette[9:12] = [153, 0, 255]
        palette[12:15] = [255, 255, 255]
    elif args.dataset == 'bc10':
        palette = [0]*15
        palette[0:3] = [255, 0, 0]
        palette[3:6] = [0,255,0]
        palette[6:9] = [0,0,255]
        palette[9:12] = [153, 0, 255]
        palette[12:15] = [255, 255, 255]
    elif args.dataset == 'wsss':
        palette = [0]*12
        palette[0:3] = [0, 64, 128]
        palette[3:6] = [64, 128, 0]
        palette[6:9] = [243, 152, 0]
        palette[9:12] = [255, 255, 255]
    elif args.dataset == 'w4l':
        palette = [0]*12
        palette[0:3] = [0, 64, 128]
        palette[3:6] = [64, 128, 0]
        palette[6:9] = [243, 152, 0]
        palette[9:12] = [255, 255, 255]
    elif args.dataset == 'ring':
        palette = [0] * 6
        palette[0:3] = [68, 0, 83]
        palette[3:6] = [254, 230, 35]
    elif args.dataset == 'glas':
        palette = [0] * 6
        palette[0:3] = [0, 64, 128]
        palette[3:6] = [64, 128, 0]
    elif args.dataset == 'crag':
        palette = [0] * 6
        palette[0:3] = [254, 230, 35]
        palette[3:6] = [0, 0, 0]
        # palette[0:3] = [255, 255, 255]
        # palette[3:6] = [0, 0, 0]
    elif args.dataset == 'gcss':
        palette = [0]*18
        palette[0:3] = [255, 255, 255]
        palette[3:6] = [255,0,0]
        palette[6:9] = [64,128,0]
        palette[9:12] = [0, 255, 255]
        palette[12:15] = [255, 165, 0]
        palette[15:18] = [68,0,83]
    elif args.dataset == 'zjch':
        palette = [0]*15
        palette[0:3] = [205,51,51]
        palette[3:6] = [0,255,0]
        palette[6:9] = [65,105,225]
        palette[9:12] = [255,165,0]
        palette[12:15] = [255, 255, 255]
    PMpath = os.path.join(args.dataroot,'train_PM')
    if not os.path.exists(PMpath):
        os.mkdir(PMpath)
    model = getattr(importlib.import_module("network.resnet38_cls"), 'Net_CAM')(n_class=args.n_class)
    model.load_state_dict(torch.load(args.weights, map_location=device), strict=False)
    model.eval()
    model.to(device)
    ##
    fm = 'b4_5'
    savepath = os.path.join(PMpath,'PM_'+'res38d_wavecam'+fm)
    if not os.path.exists(savepath):
        os.mkdir(savepath)
    create_pseudo_mask(model, args.dataroot, fm, savepath, args.n_class, palette, args.dataset, device=device)
    ##
    fm = 'b5_2'
    savepath = os.path.join(PMpath,'PM_'+'res38d_wavecam'+fm)
    if not os.path.exists(savepath):
        os.mkdir(savepath)
    create_pseudo_mask(model, args.dataroot, fm, savepath, args.n_class, palette, args.dataset, device=device)
    ##
    fm = 'bn7'
    savepath = os.path.join(PMpath,'PM_'+'res38d_wavecam'+fm)
    if not os.path.exists(savepath):
        os.mkdir(savepath)

    create_pseudo_mask(model, args.dataroot, fm, savepath, args.n_class, palette, args.dataset, device=device)
