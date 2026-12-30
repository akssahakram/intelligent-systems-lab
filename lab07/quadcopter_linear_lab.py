"""Linear Classification for Quadcopter Flight-Mode Recognition.
Install: pip install numpy pandas matplotlib scikit-learn pillow
Optional separate feature experiment: python quadcopter_linear_lab.py --magnitude
Run: python quadcopter_linear_lab.py
Headless: python quadcopter_linear_lab.py --no-gui
Noiseless reference: python quadcopter_linear_lab.py --noise 0 --out noiseless_results
"""
import os
# Small matrix products are faster with one BLAS thread.
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var] = '1'
import queue
import threading
import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from sklearn.metrics import (accuracy_score, confusion_matrix,
    precision_recall_fscore_support, roc_curve, roc_auc_score)
import sklearn

FEATURES = 'x y z vx vy vz phi theta psi p q r'.split()
UNITS = ['m']*3 + ['m/s']*3 + ['rad']*3 + ['rad/s']*3
CLASSES = ['STRAIGHT', 'GENTLE TURN']
COLORS = ['#2563eb', '#ea580c']
MODELS = ['Logistic Regression', 'Linear SVM']
MC = ['#2563eb', '#9333ea']
DT, LR, BATCH, EPOCHS, PATIENCE, L2 = .1, .01, 64, 200, 15, 1e-4

DEFAULT_NOISE = 8.0
NOISE_SD = np.repeat([.03, .03, .003, .005], 3)

def simulate(seed=42, noise=DEFAULT_NOISE):
    rng = np.random.default_rng(seed)
    measurement_rng = np.random.default_rng(np.random.SeedSequence([seed, 1201]))
    flights, masks = [], []
    for fid in range(50):
        # Jointly choose duration and segment lengths, in sample units.
        while True:
            nseg = rng.integers(4, 8)
            lengths = rng.integers(30, 81, nseg)
            if 300 <= lengths.sum() <= 450:
                break
        # Both labels in every flight; randomized order, approximately balanced.
        modes = np.array([0]*(nseg//2) + [1]*(nseg//2) +
                         ([rng.integers(2)] if nseg%2 else []))
        rng.shuffle(modes)
        label = np.repeat(modes, lengths)
        omega = np.repeat([rng.uniform(-.02,.02) if m==0 else
                           rng.choice([-1,1])*rng.uniform(.05,.20)
                           for m in modes], lengths)
        # Simulator ground truth for post-test subgroup counts only.
        direction = np.where(label == 0, "Straight", np.where(omega > 0, "Left", "Right"))
        vh = np.repeat(rng.uniform(2,5,nseg), lengths)
        vz = np.repeat(rng.uniform(-.025,.025,nseg), lengths)
        keep = np.ones(len(label), dtype=bool)
        for k in np.cumsum(lengths)[:-1]:
            # Ramp centred on boundary, lasting 0.5–1.0 seconds.
            span = int(rng.integers(5,11))
            a, b = k-span//2, k+(span+1)//2
            u = np.linspace(0,1,b-a+2)[1:-1]
            u = u*u*(3-2*u)
            for arr in (omega,vh,vz):
                arr[a:b] = arr[a-1] + u*(arr[b]-arr[a-1])
            keep[k-5:k+5] = False
        heading = rng.uniform(-np.pi,np.pi) + np.r_[0,np.cumsum(omega[:-1])*DT]
        vx, vy = vh*np.cos(heading), vh*np.sin(heading)
        x = rng.uniform(-20,20)+np.r_[0,np.cumsum(vx[:-1])*DT]
        y = rng.uniform(-20,20)+np.r_[0,np.cumsum(vy[:-1])*DT]
        z = rng.uniform(2,8)+np.r_[0,np.cumsum(vz[:-1])*DT]
        phi, theta = np.arctan(vh*omega/9.81), np.arctan2(vz,vh)
        psi = (heading+np.pi)%(2*np.pi)-np.pi
        # Differentiate unwrapped heading to avoid false yaw-rate spikes.
        X = np.column_stack([x,y,z,vx,vy,vz,phi,theta,psi,
                np.gradient(phi,DT),np.gradient(theta,DT),np.gradient(heading,DT)])
        if noise:
            X += measurement_rng.normal(size=X.shape) * (noise * NOISE_SD)
            X[:,8] = (X[:,8]+np.pi)%(2*np.pi)-np.pi
        df = pd.DataFrame(X,columns=FEATURES)
        df['label'],df['flight_id'],df['time'] = label,fid,np.arange(len(label))*DT
        df['turn_direction'] = direction
        flights.append(df)
        masks.extend(keep)
    raw = pd.concat(flights,ignore_index=True)
    clean = raw.loc[masks].copy()
    assert np.isfinite(raw[FEATURES].to_numpy()).all()
    assert set(clean.label)=={0,1}
    assert clean.groupby('flight_id').label.nunique().eq(2).all()
    return raw, clean

def split_flights(df,seed):
    # Stratify approximately by per-flight turn fraction: choose the most
    # balanced assignment of 100 randomized flight-level draws
    # using class proportions only, before fitting any model.
    rng=np.random.default_rng(seed)
    ids=df.flight_id.unique()
    fractions=df.groupby('flight_id').label.agg(['sum','count'])
    target=df.label.mean()
    best=None
    for _ in range(100):
        p=rng.permutation(ids)
        groups=[p[:35],p[35:42],p[42:]]
        error=sum(abs(fractions.loc[g,'sum'].sum()/fractions.loc[g,'count'].sum()-target)
                  for g in groups)
        if best is None or error<best[0]: best=(error,groups)
    groups=best[1]
    assert len(set(np.concatenate(groups)))==50
    return dict(zip(['Train','Validation','Test'],groups))

def get_split(df,ids,seed):
    return df[df.flight_id.isin(ids)].sample(frac=1,random_state=seed).reset_index(drop=True)

def feature_matrix(df, magnitude):
    """Derive turn strength from the observed yaw rate, before scaling."""
    state = df[FEATURES].to_numpy()
    if magnitude:
        return np.column_stack((state, np.abs(state[:, FEATURES.index('r')])))
    return state


def arrays(df, mu, scale):
    state = feature_matrix(df, len(mu) > len(FEATURES))
    return (state - mu) / scale, df.label.to_numpy()


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-500,500)))

def loss(z,y,w,model):
    data=np.mean(np.logaddexp(0,z)-y*z) if model==MODELS[0] else np.maximum(0,1-(2*y-1)*z).mean()
    return float(data+.5*L2*np.dot(w,w))

def fit_candidate(train_df,val_df,model,seed,magnitude,turn_focused):
    state=feature_matrix(train_df,magnitude)
    mu=state.mean(axis=0)
    scale=state.std(axis=0)
    scale[scale==0]=1
    if turn_focused:
        # A fixed training prior: shrink nuisance inputs relative to bank and yaw rate.
        factors = np.ones(len(mu))
        factors[[j for j,name in enumerate(FEATURES) if name not in ('phi','r')]] = 10.0
        scale = scale * factors
    X,y=arrays(train_df,mu,scale)
    V,v=arrays(val_df,mu,scale)
    rng=np.random.default_rng(seed)
    w=np.zeros(len(mu)); b=0.
    hist=[]; best_loss=np.inf; best_epoch=0; start=time.perf_counter()
    for ep in range(1,EPOCHS+1):
        order=rng.permutation(len(y))
        for j in range(0,len(y),BATCH):
            idx=order[j:j+BATCH]; A,t=X[idx],y[idx]
            z=A@w+b
            if model==MODELS[0]:
                err=sigmoid(z)-t
            else:
                signed=2*t-1
                err=-signed*(signed*z<1)
            w-=LR*(A.T@err/len(idx)+L2*w)
            b-=LR*err.mean()
        z=X@w+b; zv=V@w+b
        tl,vl=loss(z,y,w,model),loss(zv,v,w,model)
        hist.append([tl,vl,np.mean((z>=0)==y),np.mean((zv>=0)==v)])
        if vl<best_loss:
            best_loss,best_epoch=vl,ep
            bw,bb=w.copy(),b
        if ep-best_epoch>=PATIENCE:
            break
    return dict(w=bw,b=bb,mu=mu,scale=scale,history=np.array(hist),
                best=best_epoch,epochs=ep,seconds=time.perf_counter()-start,
                stop='Early stopping' if ep-best_epoch>=PATIENCE else 'Maximum epochs')

def train(train_df, val_df, model, seed, magnitude=False):
    """Choose the input weighting and decision offset on validation flights only."""
    best = None
    start = time.perf_counter()
    for focused in (False, True):
        fit = fit_candidate(train_df, val_df, model, seed, magnitude, focused)
        z, y = scores(fit, val_df)
        thresholds = np.unique(np.r_[0.0, np.quantile(z, np.arange(.05, 1., .05))])
        # Prefer the customary zero cutoff when validation accuracies tie.
        cutoff = max(thresholds, key=lambda t: (np.count_nonzero((z >= t) == y), -abs(t)))
        correct = np.count_nonzero((z >= cutoff) == y)
        if best is None or correct > best['validation_correct']:
            fit.update(cutoff=float(cutoff), validation_correct=int(correct),
                       weighting='turn-focused' if focused else 'uniform')
            best = fit
    best['seconds'] = time.perf_counter()-start
    return best


def scores(m,df):
    X,y=arrays(df,m['mu'],m['scale'])
    return X@m['w']+m['b'],y

def evaluate(m,df,model):
    z,y=scores(m,df); pred=(z>=m['cutoff']).astype(int)
    p,r,f,_=precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
    return dict(accuracy=accuracy_score(y,pred),auc=roc_auc_score(y,z),
                loss=loss(z,y,m['w'],model),
                bce=float(np.mean(np.logaddexp(0,z)-y*z)) if model==MODELS[0] else np.nan,
                cm=confusion_matrix(y,pred,labels=[0,1]),p=p,r=r,f=f,
                z=z,y=y)

def newfig(title,rows=1,cols=1,size=(11,6)):
    fig=Figure(figsize=size,layout='constrained')
    fig.suptitle(title,fontsize=15,fontweight='bold')
    return fig,fig.subplots(rows,cols,squeeze=False)

def segmented(ax,x,y,labels):
    pts=np.column_stack([x,y])
    seg=np.stack([pts[:-1],pts[1:]],axis=1)
    ax.add_collection(LineCollection(seg,colors=np.array(COLORS)[labels[:-1]],linewidths=2))
    ax.autoscale()
    for i,n in enumerate(CLASSES): ax.plot([],[],color=COLORS[i],label=n)
    ax.legend(fontsize=8)

def experiment(seed=42,noise=DEFAULT_NOISE,magnitude=False):
    raw,clean=simulate(seed,noise)
    ids=split_flights(clean,seed+1)
    data={s:get_split(clean,g,seed+2+i) for i,(s,g) in enumerate(ids.items())}
    assert all(set(d.label)=={0,1} for d in data.values())
    models={m:train(data['Train'],data['Validation'],m,seed+3,magnitude=magnitude) for m in MODELS}
    metrics={m:{s:evaluate(models[m],d,m) for s,d in data.items()} for m in MODELS}
    return raw,clean,ids,data,models,metrics

def size_experiment(seed,repeats,clean,ids,data,progress,magnitude=False):
    learning={}
    sizes=[7,14,21,28,35]
    rng=np.random.default_rng(seed+4)
    for n in sizes:
        progress(f'Learning curve: {n}/35 training flights')
        learning[n]={m:[] for m in MODELS}
        for rep in range(repeats):
            subset=rng.choice(ids['Train'],n,replace=False)
            d=get_split(clean,subset,seed+5+rep)
            for m in MODELS:
                fit=train(d,data['Validation'],m,seed+3+rep,magnitude=magnitude)
                ev=evaluate(fit,data['Test'],m)
                learning[n][m].append([ev['accuracy'],ev['auc']])
    return learning

def plots(raw, data, models, metrics):
    names=FEATURES + (['|r|'] if len(models[MODELS[0]]['w'])>12 else [])
    d=data["Test"]
    f,a=newfig('Same held-out flights | test accuracy comparison',size=(10.8,6))
    ax=a[0,0]
    values=[100*metrics[m]['Test']['accuracy'] for m in MODELS]
    bars=ax.bar(MODELS,values,color=['#547d99','#b56835'],width=.50)
    ax.bar_label(bars,fmt='%.2f%%',padding=5,fontsize=12)
    ax.set(ylabel='Test accuracy (%)',ylim=(0,105),yticks=np.arange(0,101,20))
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.17)
    ax.spines[['top','right']].set_visible(False)
    yield 'Accuracy comparison',f
    f,a=newfig('Classification boundaries • '+('12 raw features + |r|' if len(names)>12 else '12 raw features'),1,2)
    # Exact 2D slice of full model: all ten other inputs fixed at train mean.
    for i,m in enumerate(MODELS):
        ax=a[0,i]; fit=models[m]
        j,k=FEATURES.index('phi'),FEATURES.index('r')
        xx=np.linspace(d.phi.min()-.01,d.phi.max()+.01,240)
        yy=np.linspace(d.r.min()-.02,d.r.max()+.02,240)
        U,V=np.meshgrid(xx,yy)
        Z=fit['w'][j]*(U-fit['mu'][j])/fit['scale'][j]+fit['w'][k]*(V-fit['mu'][k])/fit['scale'][k]+fit['b']
        if len(fit['w'])>len(FEATURES):
            Z += fit['w'][-1]*(np.abs(V)-fit['mu'][-1])/fit['scale'][-1]
        cutoff=fit['cutoff']
        ax.contourf(U,V,(Z>=cutoff).astype(int),levels=[-.5,.5,1.5],cmap=ListedColormap(COLORS),alpha=.13)
        levels=sorted({v for v in ([-1,cutoff,1] if i else [cutoff]) if Z.min()<v<Z.max()})
        if levels:
            cs=ax.contour(U,V,Z,levels=levels,colors='black',linestyles=['-' if v==cutoff else '--' for v in levels])
            ax.clabel(cs,fmt=lambda v:'boundary' if np.isclose(v,cutoff) else f'margin {v:+.0f}',fontsize=8)
        if cutoff not in levels: ax.text(.02,.97,'Boundary outside displayed slice',transform=ax.transAxes,va='top',fontsize=8)
        for c,n in enumerate(CLASSES):
            dd=d[d.label==c]; ax.scatter(dd.phi,dd.r,s=8,alpha=.45,color=COLORS[c],label=n)
        ax.set(xlabel='Roll phi (rad)',ylabel='Yaw rate r (rad/s)',title=m)
        ax.legend(fontsize=8,loc='lower right')
    f.supxlabel('Shading fixes ten inputs at training means. Dots project the actual test samples.',fontsize=9)
    yield 'CN boundaries',f
    f,a=newfig('1. Chronological flight trajectories',2,2)
    for i,fid in enumerate(raw.flight_id.unique()[:2]):
        d=raw[raw.flight_id==fid]
        segmented(a[i,0],d.x,d.y,d.label.to_numpy())
        a[i,0].set(xlabel='x (m)',ylabel='y (m)',title=f'Flight {fid}: x–y path',aspect='equal')
        segmented(a[i,1],d.time,d.z,d.label.to_numpy())
        a[i,1].set(xlabel='Time (s)',ylabel='Altitude z (m)',title=f'Flight {fid}: altitude')
    yield 'Trajectories',f
    f,a=newfig('2. Class balance by independent flight split')
    ax=a[0,0]; x=np.arange(3)
    for i,name in enumerate(CLASSES):
        counts=[int((d.label==i).sum()) for d in data.values()]
        bars=ax.bar(x+(i-.5)*.35,counts,.35,label=name,color=COLORS[i])
        ax.bar_label(bars,labels=[f'{c:,}\n{100*c/len(d):.1f}%' for c,d in zip(counts,data.values())],padding=3)
    ax.set(xticks=x,xticklabels=list(data),ylabel='Samples')
    ax.set_ylim(0,ax.get_ylim()[1]*1.15); ax.legend()
    yield 'Class distribution',f
    f,a=newfig('3. Training and validation objectives',2,2)
    for i,m in enumerate(MODELS):
        h=models[m]['history']; e=np.arange(1,len(h)+1); best=models[m]['best']
        for j in range(2):
            ax=a[i,j]
            ax.plot(e,h[:,j*2],label='Train'); ax.plot(e,h[:,j*2+1],label='Validation')
            ax.axvline(best,color='black',ls='--',label=f'Best loss epoch {best}')
            ax.set(xlabel='Epoch',ylabel=('BCE + L2' if i==0 else 'Hinge + L2') if j==0 else 'Accuracy',title=m)
            ax.legend(fontsize=8); ax.grid(alpha=.2)
    yield 'Learning history',f
    f,a=newfig('4. Test confusion matrices (Gentle turn = 1)',1,2)
    for i,m in enumerate(MODELS):
        ev=metrics[m]['Test']; cm=ev['cm']; ax=a[0,i]
        ax.imshow(cm,cmap='Blues',vmin=0)
        for r in range(2):
            for c in range(2):
                ax.text(c,r,f'{cm[r,c]:,}\n{100*cm[r,c]/cm[r].sum():.1f}%',ha='center',va='center',
                        color='white' if cm[r,c]>cm.max()/2 else 'black',fontsize=14)
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=CLASSES,yticklabels=CLASSES,
               xlabel='Predicted class',ylabel='True class',title=f'{m}\nAccuracy {ev["accuracy"]:.2%}')
    yield 'Confusion matrices',f
    f,a=newfig('5. ROC comparison on unseen flights')
    ax=a[0,0]
    for i,m in enumerate(MODELS):
        ev=metrics[m]['Test']; z=ev['z']
        fp,tp,_=roc_curve(ev['y'],sigmoid(z) if i==0 else z)
        ax.plot(fp,tp,color=MC[i],label=f'{m}: AUC {ev["auc"]:.3f}')
    ax.plot([0,1],[0,1],'k--',label='Chance')
    ax.set(xlabel='False positive rate',ylabel='True positive rate',xlim=(0,1),ylim=(0,1.02)); ax.legend(); ax.grid(alpha=.2)
    yield 'ROC',f
    f,a=newfig('6. Feature distributions: test set',2,3)
    d=data['Test']
    for ax,feat in zip(a.flat,['phi','r','vz','theta']):
        edges=np.histogram_bin_edges(d[feat],bins=35)
        for i,n in enumerate(CLASSES):
            ax.hist(d.loc[d.label==i,feat],bins=edges,density=True,alpha=.55,color=COLORS[i],label=n)
        ax.set(xlabel=f'{feat} ({UNITS[FEATURES.index(feat)]})',ylabel='Density'); ax.legend(fontsize=7)
    ax=a[1,1]
    for i,n in enumerate(CLASSES):
        dd=d[d.label==i]; ax.scatter(dd.phi,dd.r,s=7,alpha=.5,c=COLORS[i],label=n)
    ax.set(xlabel='Roll phi (rad)',ylabel='Yaw rate r (rad/s)'); ax.legend(fontsize=7)
    ax=a[1,2]; x=np.arange(len(names))
    for i,m in enumerate(MODELS): ax.bar(x+(i-.5)*.35,models[m]['w'],.35,color=MC[i],label=m)
    ax.set(xticks=x,xticklabels=names,ylabel='Coefficient after input weighting'); ax.tick_params(axis='x',labelrotation=45); ax.legend(fontsize=7)
    yield 'Feature analysis',f

def size_plot(learning):
    f,a=newfig('7. Effect of independent training-flight count',1,2)
    for j,name in enumerate(['Test accuracy','ROC-AUC']):
        ax=a[0,j]; sizes=list(learning)
        for i,m in enumerate(MODELS):
            arr=np.array([learning[n][m] for n in sizes])[:,:,j]*100
            ax.errorbar(sizes,arr.mean(1),yerr=arr.std(1,ddof=1) if arr.shape[1]>1 else np.zeros(len(sizes)),
                        marker='o',capsize=4,label=m,color=MC[i])
        ax.set(xlabel='Training flights',ylabel=name+' (%)',xticks=sizes); ax.legend(fontsize=8); ax.grid(alpha=.25)
    yield 'Flight-count experiment',f

def report(seed,noise,repeats,raw,clean,ids,data,models,metrics):
    lines=[f'Seeds: simulator {seed}; split {seed+1}; model {seed+3}; subsets {seed+4}',
           f'Python packages: numpy {np.__version__}, pandas {pd.__version__}, sklearn {sklearn.__version__}, matplotlib {matplotlib.__version__}',
           f'50 flights; dt={DT}s; 4–7 segments; 3–8s per segment; 30–45s flights; speed 2–5m/s; noise multiplier={noise}',
           f'Independent Gaussian measurement noise SD: position {noise*.03:.3f} m, velocity {noise*.03:.3f} m/s, attitude {noise*.003:.3f} rad, body rates {noise*.005:.3f} rad/s. Labels use the commanded mode.',
           'Schema: '+','.join(raw.columns),f'Raw samples: {len(raw):,}; retained samples: {len(clean):,}',
           f'LR={LR}; minibatch={BATCH}; max epochs={EPOCHS}; patience={PATIENCE}; L2={L2}; repetitions={repeats}',
           'Disjoint flights: '+str(all(not(set(a)&set(b)) for i,a in enumerate(ids.values()) for b in list(ids.values())[i+1:]))]
    for s,g in ids.items():
        d=data[s]; lines.append(f'{s}: {len(g)} flights {sorted(g.tolist())}; {len(d)} samples; straight={(d.label==0).sum()}, turn={(d.label==1).sum()}')
    rows=[]
    for m in MODELS:
        fit=models[m]; h=fit['history']; best=fit['best']
        lines.extend(['',m,f'Validation-selected input weighting: {fit["weighting"]}; decision cutoff: {fit["cutoff"]:.6g}',f'Epochs={fit["epochs"]}; best loss epoch={best}; highest validation accuracy epoch={h[:,3].argmax()+1}; {fit["stop"]}; training time={fit["seconds"]:.3f}s',
                      f'Train/validation objective at best epoch: {h[best-1,0]:.5f}/{h[best-1,1]:.5f}',
                      'Largest absolute weights after input scaling: '+', '.join(f'{(FEATURES+["|r|"])[i]} {fit["w"][i]:+.4f}' for i in np.argsort(abs(fit['w']))[-3:][::-1])])
        for s,d in data.items():
            ev=metrics[m][s]
            for c,n in enumerate(CLASSES):
                rows.append(dict(Model=m,Split=s,Flights=len(ids[s]),Samples=len(d),Class=n,Class_count=int((d.label==c).sum()),
                                 Score_cutoff=fit['cutoff'],Input_weighting=fit['weighting'],Accuracy=ev['accuracy'],Objective=ev['loss'],Cross_entropy=ev['bce'],ROC_AUC=ev['auc'],
                                 Precision=ev['p'][c],Recall=ev['r'][c],F1=ev['f'][c]))
        ev=metrics[m]['Test']
        if best < len(h) and h[-1,0] < h[best-1,0] and h[-1,1] > h[best-1,1]:
            lines.append('After the selected epoch, training objective decreased while validation objective increased: evidence of some overfitting.')
        else:
            lines.append('No simultaneous decrease in training objective and increase in validation objective from the best epoch to the final epoch; inspect the full curves for fluctuations.')
        lines.append(f'Test accuracy {ev["accuracy"]:.2%}; AUC {ev["auc"]:.3f}; lower recall: '+(CLASSES[int(np.argmin(ev['r']))] if not np.isclose(*ev['r']) else 'Tie'))
    lines.extend(['','Interpretation:',
        'Compare training and validation curves: a rising validation objective with falling training objective indicates overfitting; both high suggest underfitting; flattening suggests convergence.',
        'Roll and yaw rate are physically meaningful: positive and negative turns occupy opposite lobes, so one linear hyperplane cannot isolate both from the straight cluster.',
        'Large standardized weights are associations, not proof of causality. Inspect the feature plots and class recalls.',
        'Row-wise splitting leaks correlated observations from a single flight. Shuffling hides sequence order but does not eliminate physical correlation.',
        'The test set is kept fixed for the prespecified flight-count experiment, never used for model selection.',
        'SVM uses hinge loss and signed scores for ROC, not probabilities or BCE. Each model predicts turn when its score reaches its validation-selected cutoff. Epoch accuracy curves use the initial zero cutoff.',
        'Boundary panels are exact slices, not complete 12-dimensional projections. Dashed SVM contours are functional margins ±1.',
        'The raw-feature baseline illustrates the signed-turn limitation. Adding |r| lets the model respond to both directions.'])
    return '\n'.join(lines),pd.DataFrame(rows)


def run_lab(args, emit):
    """All numerical work and PNG rendering happen outside the Tk event loop."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    emit('status', 'Generating flights and fitting both models…')
    raw, clean, ids, data, models, metrics = experiment(args.seed, args.noise, args.magnitude)
    setting = '12 raw + |r| (optional)' if args.magnitude else '12 raw features'
    notes, table = report(args.seed, args.noise, args.repeats, raw, clean, ids, data, models, metrics)
    table['Features'] = setting
    test = data['Test']
    direction_rows = []
    for model in MODELS:
        predicted_turn = metrics[model]['Test']['z'] >= models[model]['cutoff']
        for direction in ('Left', 'Right'):
            selected = test.turn_direction.to_numpy() == direction
            total = int(selected.sum())
            correct = int(predicted_turn[selected].sum())
            direction_rows.append(dict(Model=model, Direction=direction, Turn_samples=total,
                                       Recognized_as_turn=correct, Recall=correct/total if total else np.nan))
    directions = pd.DataFrame(direction_rows)
    directions.to_csv(output/'turn_direction_recall.csv', index=False)
    notes = setting + '\n' + notes + '\n\nHeld-out turns by commanded direction\n' + directions.round(4).to_string(index=False)
    emit('scores', setting+'   |   '+'    |    '.join(f"{m}: {metrics[m]['Test']['accuracy']:.2%}" for m in MODELS))
    emit('raw', raw)
    emit('summary', notes + '\n\n' + table.round(4).to_string(index=False, na_rep='—'))
    table.to_csv(output/'results.csv',index=False)
    (output/'interpretation.txt').write_text(notes,encoding='utf-8')

    # Submission follows the reference: three figures plus a machine-readable table.
    from shutil import copyfile
    submission = output / '2023_MC_71'
    submission.mkdir(exist_ok=True)
    figure_files = {'Accuracy comparison':'accuracy_comparison.png',
                    'Confusion matrices':'confusion_matrices.png',
                    'CN boundaries':'decision_boundaries.png'}
    summary_rows = []
    for model in MODELS:
        ev = metrics[model]['Test']
        correct = int(np.trace(ev['cm']))
        summary_rows.append({'model':model,'test_flights':len(ids['Test']),
                             'test_samples':len(test),'correct_predictions':correct,
                             'test_accuracy_percent':round(100*ev['accuracy'],2)})
    pd.DataFrame(summary_rows).to_csv(submission/'test_accuracy_comparison.csv',index=False)

    def save_figures(figures):
        for name, figure in figures:
            filename = output/(name.lower().replace(' ', '_')+'.png')
            FigureCanvasAgg(figure)
            figure.savefig(filename,dpi=140)
            if name in figure_files:
                copyfile(filename,submission/figure_files[name])
            emit('figure', (name, filename))
            figure.clear()

    emit('status', 'Preparing dashboard figures…')
    save_figures(plots(raw, data, models, metrics))
    raw.to_csv(output/'raw_flights.csv',index=False)
    clean.to_csv(output/'clean_samples.csv',index=False)
    pd.DataFrame([(s,int(i)) for s,g in ids.items() for i in g],
                 columns=['split','flight_id']).to_csv(output/'flight_split.csv',index=False)
    learning = size_experiment(args.seed, args.repeats, clean, ids, data, lambda msg: emit('status',msg), magnitude=args.magnitude)
    pd.DataFrame([(n,m,i+1,*v) for n,g in learning.items() for m,vals in g.items() for i,v in enumerate(vals)],
                 columns=['training_flights','model','repeat','test_accuracy','test_auc']).to_csv(output/'learning_curve.csv',index=False)
    save_figures(size_plot(learning))
    emit('done', f'Completed. Results saved in {output.resolve()}')

def dashboard(root, args):
    import tkinter as tk
    from tkinter import ttk
    from tkinter.scrolledtext import ScrolledText
    from PIL import Image, ImageTk
    root.title('Quadcopter flight-mode recognition')
    root.geometry('1120x720')
    messages = queue.Queue()
    status = tk.StringVar(value='Starting experiment…')
    scores_text = tk.StringVar(value='Held-out flight accuracy')
    ttk.Label(root,textvariable=scores_text,font=('TkDefaultFont',15,'bold'),padding=10).pack(anchor='w')
    ttk.Label(root,textvariable=status,padding=(10,0,10,8)).pack(anchor='w')
    body=ttk.Frame(root,padding=8)
    body.pack(fill='both',expand=True)
    nav=tk.Listbox(body,width=23,exportselection=False,activestyle='none',font=('TkDefaultFont',11))
    nav.pack(side='left',fill='y')
    view=ttk.Frame(body)
    view.pack(side='left',fill='both',expand=True)
    names=['Accuracy comparison','CN boundaries','Confusion matrices','ROC','Trajectories',
           'Class distribution','Learning history','Feature analysis','Flight-count experiment','Raw flight explorer','Results']
    for name in names: nav.insert('end',name)
    nav.selection_set(0)
    drawing=tk.Canvas(view,highlightthickness=0,background='white')
    drawing.pack(fill='both',expand=True)
    summary=ScrolledText(view,wrap='word',font=('TkFixedFont',10))
    raw_panel=ttk.Frame(view)
    choice=tk.StringVar(value='0')
    ttk.Label(raw_panel,text='Flight ID').pack(anchor='w')
    combo=ttk.Combobox(raw_panel,textvariable=choice,state='readonly',width=8,values=list(range(50)))
    combo.pack(anchor='w')
    path_canvas=tk.Canvas(raw_panel,background='white',highlightthickness=0)
    path_canvas.pack(fill='both',expand=True)
    raw=None
    paths={}
    loaded_name=None
    original=None
    resize_job=None

    def draw_path(event=None):
        path_canvas.delete('all')
        if raw is None: return
        d=raw[raw.flight_id==int(choice.get())]
        w,h=path_canvas.winfo_width(),path_canvas.winfo_height()
        if w<100 or h<100: return
        x,y=d.x.to_numpy(),d.y.to_numpy()
        scale=min((w-64)/max(float(np.ptp(x)),.01),(h-90)/max(float(np.ptp(y)),.01))
        px=w/2+(x-(x.max()+x.min())/2)*scale
        py=h/2-(y-(y.max()+y.min())/2)*scale
        labels=d.label.to_numpy()
        starts=np.r_[0,np.flatnonzero(np.diff(labels))+1]
        for a,b in zip(starts,np.r_[starts[1:],len(x)-1]):
            points=np.column_stack([px[a:b+1],py[a:b+1]]).ravel().tolist()
            if len(points)>=4: path_canvas.create_line(*points,fill=COLORS[labels[a]],width=3)
        path_canvas.create_text(12,12,anchor='nw',text=f'Flight {choice.get()}  •  {len(d)*DT:.1f} s  •  horizontal path (equal scales)')
        path_canvas.create_text(12,h-20,anchor='w',text='Blue: straight     Orange: gentle turn')
    combo.bind('<<ComboboxSelected>>',draw_path)
    path_canvas.bind('<Configure>',draw_path)

    def render(event=None):
        nonlocal loaded_name, original, resize_job
        resize_job=None
        if not nav.curselection(): return
        name=names[nav.curselection()[0]]
        for item in (drawing,summary,raw_panel): item.pack_forget()
        if name=='Results':
            summary.pack(fill='both',expand=True)
            return
        if name=='Raw flight explorer':
            raw_panel.pack(fill='both',expand=True)
            draw_path()
            return
        drawing.pack(fill='both',expand=True)
        drawing.update_idletasks()
        drawing.delete('all')
        if name not in paths:
            drawing.create_text(18,20,anchor='nw',text='This figure will appear when its calculation finishes.')
            return
        if loaded_name!=name:
            with Image.open(paths[name]) as img: original=img.convert('RGB')
            loaded_name=name
        w,h=max(1,drawing.winfo_width()),max(1,drawing.winfo_height())
        factor=min(w/original.width,h/original.height)
        size=(max(1,int(original.width*factor)),max(1,int(original.height*factor)))
        drawing.photo=ImageTk.PhotoImage(original.resize(size,Image.Resampling.BILINEAR))
        drawing.create_image(w/2,h/2,image=drawing.photo)

    def schedule_render(event=None):
        nonlocal resize_job
        if resize_job is not None: root.after_cancel(resize_job)
        resize_job=root.after(80,render)
    # Listen on the stable parent so displaying a panel does not trigger another redraw.
    view.bind('<Configure>',schedule_render)
    nav.bind('<<ListboxSelect>>',schedule_render)
    def poll():
        nonlocal raw
        while not messages.empty():
            kind,value=messages.get_nowait()
            if kind in ('status','done','error'): status.set(value)
            elif kind=='scores': scores_text.set(value)
            elif kind=='raw':
                raw=value
                draw_path()
            elif kind=='summary':
                summary.insert('1.0',value)
                summary.configure(state='disabled')
            elif kind=='figure':
                name,path=value
                paths[name]=path
                if nav.curselection() and names[nav.curselection()[0]]==name: schedule_render()
            if kind in ('done','error'): return
        root.after(120,poll)
    def worker():
        try: run_lab(args,lambda kind,value: messages.put((kind,value)))
        except Exception as exc:
            import traceback
            traceback.print_exc()
            messages.put(('error',f'Experiment stopped: {exc}'))
    threading.Thread(target=worker,daemon=True).start()
    root.after(100,poll)
    root.mainloop()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-gui',action='store_true')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--noise',type=float,default=DEFAULT_NOISE,help='Sensor noise multiplier (default 8; use 0 for exact states)')
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--magnitude',action='store_true',help='Use the optional |r| extension for both models')
    parser.add_argument('--out',help='Directory for CSVs and figures')
    args=parser.parse_args()
    if not args.out:
        args.out = "linear_lab_magnitude_results" if args.magnitude else "linear_lab_raw_results"
    if args.repeats<1 or args.noise<0: parser.error('repeats must be >=1 and noise >=0')
    def terminal(kind,value):
        if kind in ('status','scores','done','summary'): print(value,flush=True)
    if args.no_gui:
        run_lab(args,terminal)
        return
    try:
        import tkinter as tk
        root=tk.Tk()
    except (ImportError, RuntimeError) as exc:
        print(f'GUI unavailable ({exc}). Running in terminal mode.')
        run_lab(args,terminal)
        return
    except tk.TclError as exc:
        print(f'GUI unavailable ({exc}). Running in terminal mode.')
        run_lab(args,terminal)
        return
    dashboard(root,args)

if __name__=='__main__':
    main()
