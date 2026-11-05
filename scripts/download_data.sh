#!/usr/bin/env bash
# Fetch the two datasets into data/raw/ (ISOT from a public GitHub mirror of the
# Kaggle release; McIntire fake_or_real_news). Alternatively download ISOT from
# https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/isot data/raw/mcintire /tmp/fs_dl
git clone --depth 1 https://github.com/laxmimerit/fake-real-news-dataset /tmp/fs_dl/isot
cp /tmp/fs_dl/isot/data/Fake.csv /tmp/fs_dl/isot/data/True.csv data/raw/isot/
git clone --depth 1 https://github.com/lutzhamel/fake-news /tmp/fs_dl/mc
cp /tmp/fs_dl/mc/data/fake_or_real_news.csv data/raw/mcintire/
ls -la data/raw/*
