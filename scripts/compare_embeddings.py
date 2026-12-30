"""All-row, chunked numerical comparison (no sampling)."""
import numpy as np


def compare_arrays(old_path,new_path,chunk_size=2048):
    old=np.load(old_path,mmap_mode='r',allow_pickle=False)
    new=np.load(new_path,mmap_mode='r',allow_pickle=False)
    if old.shape!=new.shape or old.ndim!=2:
        raise ValueError(f'Embedding shape mismatch: {old.shape}, {new.shape}')
    total=old.size;absolute=squared=old_squared=cosine_sum=0.
    equal=0;maximum=0.;minimum_cosine=1.;old_norm_sum=new_norm_sum=0.
    for start in range(0,len(old),chunk_size):
        a=np.asarray(old[start:start+chunk_size],dtype=np.float64)
        b=np.asarray(new[start:start+chunk_size],dtype=np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Nonfinite embedding values')
        delta=a-b;an=np.linalg.norm(a,axis=1);bn=np.linalg.norm(b,axis=1)
        # Two zero vectors are identical; only one zero vector has cosine zero.
        cosine=np.divide((a*b).sum(1),an*bn,out=np.zeros_like(an),where=(an*bn)>0)
        cosine[(an==0)&(bn==0)]=1.
        absolute+=np.abs(delta).sum();squared+=(delta*delta).sum();old_squared+=(a*a).sum()
        equal+=int((a==b).sum());maximum=max(maximum,float(np.abs(delta).max()))
        cosine_sum+=cosine.sum();minimum_cosine=min(minimum_cosine,float(cosine.min()))
        old_norm_sum+=an.sum();new_norm_sum+=bn.sum()
    return dict(shape=list(old.shape),exact_element_fraction=equal/total,
        mean_absolute_error=float(absolute/total),max_absolute_error=maximum,
        relative_l2=float(np.sqrt(squared/old_squared)) if old_squared else None,
        mean_cosine=float(cosine_sum/len(old)),minimum_cosine=minimum_cosine,
        mean_old_norm=float(old_norm_sum/len(old)),mean_new_norm=float(new_norm_sum/len(old)))
