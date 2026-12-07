"""Frozen volume metrics, with strict case coverage and no model execution."""
import argparse
import json
import math
from pathlib import Path


def volume_counts(probabilities, target, case, cohort):
    """Threshold a complete 64x256x256 probability volume at >=0.5, without filtering.

    Caller must ensure both arrays use the same source index grid. Geometry cannot
    be inferred from arrays alone. This function does not resample or align data.
    """
    import numpy as np
    p, t = np.asarray(probabilities), np.asarray(target)
    if p.shape != (64,256,256) or t.shape != p.shape:
        raise ValueError('Expected matching complete source-grid volumes (z,y,x).')
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError('Probabilities must be finite and within [0,1].')
    if not np.isin(t,[0,1]).all():
        raise ValueError('Target must be binary 0/1; no automatic correction.')
    prediction=p>=0.5
    return dict(case=case,cohort=cohort,tp=int((prediction & (t==1)).sum()),
                pred=int(prediction.sum()),target=int(t.sum()))


def aggregate(rows, expected=None):
    """Compute macro volume metrics; reject missing, duplicate and invalid cases.

    expected is the selected frozen manifest's volumes list. Existing stored
    counts can be re-aggregated, but counts cannot prove the original threshold.
    """
    rows=list(rows)
    seen=set()
    for r in rows:
        if not isinstance(r['case'],str) or r['cohort'] not in ('IS','NC'):
            raise ValueError('Invalid case/cohort.')
        key=r['case']+'_'+r['cohort']
        if key in seen:
            raise ValueError('Duplicate case.')
        seen.add(key)
        if any(type(r[k]) is not int for k in ('tp','pred','target')):
            raise ValueError('Counts must be integers.')
        if not (0<=r['tp']<=min(r['pred'],r['target']) and
                max(r['pred'],r['target'])<=64*256*256 and
                r['pred']+r['target']-r['tp']<=64*256*256):
            raise ValueError('Impossible confusion counts.')
        if (r['cohort']=='IS' and r['target']<=0) or (r['cohort']=='NC' and r['target']!=0):
            raise ValueError('Cohort/target mismatch; do not silently omit cases.')
    if expected is not None:
        mapping={r['volume_id']:r for r in expected}
        if len(mapping)!=len(expected) or seen!=set(mapping):
            raise ValueError('Case coverage does not match the frozen manifest.')
        for r in rows:
            if r['target']!=mapping[r['case']+'_'+r['cohort']]['target_voxels']:
                raise ValueError('Evaluation target differs from frozen original label.')
    pos=[r for r in rows if r['cohort']=='IS']
    neg=[r for r in rows if r['cohort']=='NC']

    def positive_summary(items):
        """Macro average over target-positive volumes; n=0 returns null."""
        n=len(items)
        return dict(n=n,
                    dice=math.fsum(2*r['tp']/(r['pred']+r['target']) for r in items)/n if n else None,
                    iou=math.fsum(r['tp']/(r['pred']+r['target']-r['tp']) for r in items)/n if n else None,
                    missed_volumes=sum(r['tp']==0 for r in items),
                    missed_volume_rate=sum(r['tp']==0 for r in items)/n if n else None,
                    empty_prediction_volumes=sum(r['pred']==0 for r in items))
    return dict(protocol_version='20261106_v1',positive=positive_summary(pos),
                control=dict(n=len(neg),false_positive_volumes=sum(r['pred']>0 for r in neg),
                             false_positive_rate=sum(r['pred']>0 for r in neg)/len(neg) if neg else None),
                size_bins={name:positive_summary([r for r in pos if lo<=r['target']<=hi])
                           for name,lo,hi in [('1-100',1,100),('101-500',101,500),('501+',501,64*256*256)]})


def main():
    """Evaluate saved per-volume counts into a NEW file, never overwrite results."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'))
    if manifest.get('role') not in ('development','retrospective_evaluation','independent_test'):
        raise ValueError('Only an evaluation manifest is accepted.')
    if not manifest['volumes']:
        raise ValueError('No evaluation cohort is available.')
    result=aggregate(json.loads(args.counts.read_text(encoding='utf-8')),manifest['volumes'])
    result['input_note']='Stored count aggregation only; threshold/geometry must be verified from producing run.'
    with args.out.open('x',encoding='utf-8') as out:
        json.dump(result,out,ensure_ascii=False,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
