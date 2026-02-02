# python 1_train_stage1.py --dataset bcss --trainroot /mnt/disk1/backup_user/22long.nh/WaWeHis/datasets/BCSS-WSSS/train/ --testroot /mnt/disk1/backup_user/22long.nh/WaWeHis/datasets/BCSS-WSSS/test/ --gpu_id 2 --batch_size 32 --max_epoches 10
# python 2_generate_PM.py --dataset bcss --dataroot /mnt/disk1/backup_user/22long.nh/WaWeHis/datasets/BCSS-WSSS --gpu_id 2
# python 3_train_stage2.py --dataset bcss --dataroot /mnt/disk1/backup_user/22long.nh/WaWeHis/datasets/BCSS-WSSS --gpu_id 2 --batch-size 16 --epochs 10

python 1_train_stage1.py --dataset bcss --trainroot /mnt/sdb/shared/22long.nh/WaWeHis/datasets/BCSS-WSSS/train/ --testroot /mnt/sdb/shared/22long.nh/WaWeHis/datasets/BCSS-WSSS/test/ --gpu_id 2 --batch_size 32 --max_epoches 10
python 2_generate_PM.py --dataset bcss --dataroot /mnt/sdb/shared/22long.nh/WaWeHis/datasets/BCSS-WSSS --gpu_id 7 --weights ./checkpoints/stage1_checkpoint_trained_on_bcss_res38d_wavecam.pth
python 3_train_stage2.py --dataset bcss --dataroot /mnt/sdb/shared/22long.nh/WaWeHis/datasets/BCSS-WSSS --gpu_id 2 --batch-size 16 --epochs 10

