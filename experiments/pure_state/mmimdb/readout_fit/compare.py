"""Scoring and calibration for the image-only readout."""
import numpy as np
from sklearn.metrics import average_precision_score


def ap(y,z,weight):
    assert np.all(y.T@weight>0)
    return 100*average_precision_score(y,z,sample_weight=weight,average='macro')


def genre_f1(tp,n):
    return 200*np.divide(tp,np.maximum(n,1))


def thresholds(y,z,w):
    # Quantile cutpoints cover cosine scores and BCE logits on their own scales.
    # Set threshold separately for each genre using only calibration films.
    result=[]
    for j in range(y.shape[1]):
        choices=np.unique(np.r_[np.quantile(z[:,j],np.linspace(0,1,201)),0.,
                                 np.nextafter(float(z[:,j].min()),-np.inf)])
        pred=z[:,j,None].astype(np.float64)>choices
        true=w*y[:,j]
        scores=genre_f1(true@pred,pred.T@w+true.sum())
        indices=np.flatnonzero(scores==scores.max())
        result.append(choices[indices[np.abs(choices[indices]).argmin()]])
    return np.asarray(result)


def logits(x,w,b):
    return x.astype(np.float32)@w.numpy().T+b.numpy()
