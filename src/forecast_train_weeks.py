"""Add train-split predictions to saved risk-model forecasts (needed to build ranker base portfolios).

Loads data/processed/models/forecaster_<tag>.pt and writes train_mu / train_sigma (train decision weeks, offset 0)
into data/processed/forecasts/<tag>.npz. These are in-sample predictions of a model early-stopped on dev.
Usage: python src/forecast_train_weeks.py gru_news_s0 gru_news_s1 gru_news_s2
"""
import sys

import numpy as np
import torch

import common as C
from forecaster import Data, Encoder, predict


def main():
    dev = 'cuda'
    P = C.load_panel()
    for tag in sys.argv[1:]:
        ck = torch.load(f'data/processed/models/forecaster_{tag}.pt', map_location=dev)
        a = ck['args']
        data = Data(P, dev, news=a.get('news', False), inputs=a.get('inputs', 'calc'))
        data.mean, data.std = ck['mean'].to(dev), ck['std'].to(dev)
        model = Encoder(a['encoder'], data.F).to(dev)
        model.load_state_dict(ck['state'])
        mu, sig, _, _ = predict(model, data, *data.points('train', [0]))
        path = f'data/processed/forecasts/{tag}.npz'
        out = dict(np.load(path))
        out['train_mu'], out['train_sigma'] = mu.reshape(-1, P.univ.shape[1]), sig.reshape(-1, P.univ.shape[1])
        np.savez_compressed(path, **out)
        print(tag, 'train weeks', out['train_sigma'].shape, 'mean sigma %.4f' % out['train_sigma'].mean(),
              file=sys.stderr)


if __name__ == '__main__':
    main()
