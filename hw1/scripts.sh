export MUJOCO_GL=egl ; python cs224r/scripts/run_hw1.py \
    --expert_policy_file cs224r/policies/experts/Ant.pkl \
    --env_name Ant-v4 --exp_name bc_ant --n_iter 1 --eval_batch_size 5000 \
    --expert_data cs224r/expert_data/expert_data_Ant-v4.pkl


export MUJOCO_GL=egl ; python cs224r/scripts/run_hw1.py \
    --expert_policy_file cs224r/policies/experts/Ant.pkl \
    --env_name Ant-v4 --exp_name bc_ant --n_iter 1 --eval_batch_size 5000 \
    --expert_data cs224r/expert_data/expert_data_Ant-v4.pkl --expert_data_ratio 0.25;\
export MUJOCO_GL=egl ; python cs224r/scripts/run_hw1.py \
    --expert_policy_file cs224r/policies/experts/Ant.pkl \
    --env_name Ant-v4 --exp_name bc_ant --n_iter 1 --eval_batch_size 5000 \
    --expert_data cs224r/expert_data/expert_data_Ant-v4.pkl --expert_data_ratio 0.5;\
export MUJOCO_GL=egl ; python cs224r/scripts/run_hw1.py \
    --expert_policy_file cs224r/policies/experts/Ant.pkl \
    --env_name Ant-v4 --exp_name bc_ant --n_iter 1 --eval_batch_size 5000 \
    --expert_data cs224r/expert_data/expert_data_Ant-v4.pkl --expert_data_ratio 0.75


export MUJOCO_GL=egl ; python cs224r/scripts/run_hw1.py \
    --expert_policy_file cs224r/policies/experts/HalfCheetah.pkl \
    --env_name HalfCheetah-v4 --exp_name bc_halfcheetah --n_iter 1 --eval_batch_size 5000 \
    --expert_data cs224r/expert_data/expert_data_HalfCheetah-v4.pkl

export MUJOCO_GL=egl ; python cs224r/scripts/run_hw1.py \
    --expert_policy_file cs224r/policies/experts/Ant.pkl \
    --env_name Ant-v4 --exp_name bc_ant --n_iter 0 --eval_batch_size 5000 \
    --expert_data cs224r/expert_data/expert_data_Ant-v4.pkl ;\
export MUJOCO_GL=egl ; python cs224r/scripts/run_hw1.py \
    --expert_policy_file cs224r/policies/experts/HalfCheetah.pkl \
    --env_name HalfCheetah-v4 --exp_name bc_halfcheetah --n_iter 0 --eval_batch_size 5000 \
    --expert_data cs224r/expert_data/expert_data_HalfCheetah-v4.pkl

export MUJOCO_GL=egl ; python cs224r/scripts/run_hw1.py \
    --expert_policy_file cs224r/policies/experts/Ant.pkl \
    --env_name Ant-v4 --exp_name dagger_ant --n_iter 10 \
    --do_dagger --expert_data cs224r/expert_data/expert_data_Ant-v4.pkl --eval_batch_size 5000 \
    --video_log_freq -1 ;\
export MUJOCO_GL=egl ; python cs224r/scripts/run_hw1.py \
    --expert_policy_file cs224r/policies/experts/HalfCheetah.pkl \
    --env_name HalfCheetah-v4 --exp_name dagger_halfcheetah --n_iter 10 \
    --do_dagger --expert_data cs224r/expert_data/expert_data_HalfCheetah-v4.pkl --eval_batch_size 5000 \
    --video_log_freq -1

tensorboard --logdir data