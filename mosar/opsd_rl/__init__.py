# SPDX-License-Identifier: Apache-2.0
"""MOSAR glue between RoboLab, openpi and RLinf.

  robolab_env    RoboLab (Isaac Lab) tasks as an RLinf environment, with per-environment prompts
  openpi_config  the openpi data config `pi05_robolab_rl` (DROID joint-position conventions)
  prompt_assign  the student prompts of each iteration: written by the actor, read by the environments
  perenv_pose    per-environment object layouts
  perturb        the layout preset shared by training and evaluation
  patch          registers the above in RLinf (installed lazily by ../sitecustomize.py)
"""
