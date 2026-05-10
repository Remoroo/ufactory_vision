"""Editable training package — engine's creative space.

Modules:
  replay_buffer : append/sample API over (depth_crop, executed_pose, outcome)
  collect       : N-trial driver that fills the replay buffer
  finetune      : heads-only fine-tune of GGCNN on the buffer
"""
