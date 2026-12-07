#!/usr/bin/env bash
# Recompute the two panels of the main-text qualitative figure (Fig. qual) and print the peak hit counts.
cd ~/hilrp-revision; PY=~/venvs/hilrp-py312/bin/python; export CUDA_VISIBLE_DEVICES=2
F=scripts/eval/figure_qualitative.py
$PY -u $F compute --dataset coco_val --model swin_base_patch4_window7_224 --rule multi --hilrp-config gamma=0.1 --out results/qual_repro/a_multi_swin.npz
$PY -u $F compute --dataset coco_val --model efficientvit_b2 --rule small --hilrp-config attn=attnlrp,conv_gamma=0.02,gamma=0.1 --out results/qual_repro/b_small_ev2.npz
echo QUAL_DONE
