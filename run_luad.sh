python 1_train_stage1.py --dataset luad --trainroot /mnt/disk1/backup_user/22long.nh/WaWeHis/datasets/LUAD-HistoSeg/train/ --testroot /mnt/disk1/backup_user/22long.nh/WaWeHis/datasets/LUAD-HistoSeg/test/ --gpu_id 4 --batch_size 16 --max_epoches 10
python 2_generate_PM.py --dataset luad --dataroot /mnt/disk1/backup_user/22long.nh/WaWeHis/datasets/LUAD-HistoSeg --gpu_id 4 --weights ./checkpoints/stage1_checkpoint_trained_on_luad_res38d_wavecam.pth
python 3_train_stage2.py --dataset luad --dataroot /mnt/disk1/backup_user/22long.nh/WaWeHis/datasets/LUAD-HistoSeg --gpu_id 2 --batch-size 32 --epochs 10


