#!/bin/bash
RAW_DIR=data/raw/VCTK-Corpus-0.92/wav48_silence_trimmed
OUT_DIR=data/processed
MANIFEST_DIR=data/manifests

mkdir -p $OUT_DIR $MANIFEST_DIR

# python script to create multi-SR versions
python src/data/preprocess.py \
    --input_dir $RAW_DIR \
    --output_dir $OUT_DIR \
    --manifest $MANIFEST_DIR/train.json \
    --sr_set 16000 22050 24000 32000 44100 48000
