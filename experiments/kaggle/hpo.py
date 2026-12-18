# Optuna HPO for DistilBERT on E3, objective = VALIDATION AUC only. Then 3-seed retrain of best config; test + external evaluated once.
import subprocess, sys; subprocess.run([sys.executable,"-m","pip","install","-q","optuna"])
import glob, os, json, time, numpy as np, pandas as pd, torch, optuna
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import roc_auc_score
OUT="/kaggle/working"; dev="cuda"; os.makedirs(f"{OUT}/preds",exist_ok=True)
V=os.path.dirname(glob.glob("/kaggle/input/**/E3_train.csv",recursive=True)[0])
tr,va,te=[pd.read_csv(f"{V}/E3_{s}.csv") for s in ["train","val","test"]]
ext={k:pd.read_csv(f"{V}/EXT_{k}.csv") for k in ["phresh_test","perturb","legit_deeplinks"]}
NAME="distilbert-base-uncased"; tok=AutoTokenizer.from_pretrained(NAME)
@torch.no_grad()
def prob(m,urls,L):
    m.eval(); out=[]
    for i in range(0,len(urls),256):
        e=tok(list(urls[i:i+256]),truncation=True,max_length=L,padding=True,return_tensors="pt").to(dev)
        with torch.autocast("cuda",dtype=torch.float16): out.append(torch.softmax(m(**e).logits.float(),-1)[:,1].cpu().numpy())
    return np.concatenate(out)
def run(hp,seed,trial=None):
    torch.manual_seed(seed); np.random.seed(seed)
    m=AutoModelForSequenceClassification.from_pretrained(NAME,num_labels=2,dropout=hp["dropout"],seq_classif_dropout=hp["dropout"]).to(dev)
    bs,L,E=hp["bs"],hp["L"],hp["epochs"]; n=E*((len(tr)+bs-1)//bs)
    opt=torch.optim.AdamW(m.parameters(),lr=hp["lr"],weight_decay=hp["wd"])
    sch=get_linear_schedule_with_warmup(opt,int(hp["warmup"]*n),n); sc=torch.cuda.amp.GradScaler(); best,bstate=-1,None
    for ep in range(E):
        m.train(); idx=np.random.permutation(len(tr))
        for i in range(0,len(tr),bs):
            b=tr.iloc[idx[i:i+bs]]; e=tok(list(b.url),truncation=True,max_length=L,padding=True,return_tensors="pt").to(dev)
            with torch.autocast("cuda",dtype=torch.float16): loss=m(**e,labels=torch.tensor(b.label.values,device=dev)).loss
            opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update(); sch.step()
        auc=roc_auc_score(va.label,prob(m,va.url.values,L))
        if trial is not None:
            trial.report(auc,ep)
            if trial.should_prune(): raise optuna.TrialPruned()
        if auc>best: best=auc; bstate={k:v.detach().clone() for k,v in m.state_dict().items()}
    m.load_state_dict(bstate); return best,m
def objective(t):
    hp=dict(lr=t.suggest_float("lr",1e-5,1e-4,log=True),bs=t.suggest_categorical("bs",[16,32,64]),L=t.suggest_categorical("L",[64,96,128]),
            wd=t.suggest_float("wd",0,0.1),warmup=t.suggest_float("warmup",0,0.15),dropout=t.suggest_float("dropout",0.05,0.3),epochs=2)
    return run(hp,0,t)[0]
st=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=0),pruner=optuna.pruners.MedianPruner(n_startup_trials=5,n_warmup_steps=0))
st.optimize(objective,n_trials=40,timeout=75*60)
st.trials_dataframe().to_csv(f"{OUT}/optuna_trials.csv",index=False)
best=dict(st.best_params,epochs=3); json.dump(dict(best=best,val_auc=st.best_value,n_trials=len(st.trials)),open(f"{OUT}/optuna_best.json","w")); print("BEST",best,st.best_value,flush=True)
log=open(f"{OUT}/log.jsonl","w")
for seed in [0,1,2]:
    t0=time.time(); vauc,m=run(best,seed); tag=f"tuned_E3_s{seed}"
    pd.DataFrame(dict(url=te.url,label=te.label,p=prob(m,te.url.values,best["L"]))).to_csv(f"{OUT}/preds/{tag}_test.csv",index=False)
    for k,d in ext.items(): pd.DataFrame(dict(url=d.url,label=d.label,p=prob(m,d.url.values,best["L"]))).to_csv(f"{OUT}/preds/{tag}_{k}.csv",index=False)
    log.write(json.dumps(dict(tag=tag,val_auc=vauc,train_min=(time.time()-t0)/60))+"\n"); log.flush(); print(tag,vauc,flush=True)
