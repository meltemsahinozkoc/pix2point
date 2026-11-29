"""Plot completed full-Area-5 method comparisons using final checkpoints only."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np


def save(fig,root,name):
    for extension in ['png','svg']:
        fig.savefig(root/(name+'.'+extension),dpi=220,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True);args=parser.parse_args()
    data=json.loads(args.input.read_text());rows=sorted(data['results'],key=lambda r:r['miou'])
    expected={'Scratch FP32','Baseline','Random','Consistency','Bilinear','Patch reliability','Joint'}
    if len(rows)!=7 or {r['method'] for r in rows}!=expected:raise ValueError('Incomplete method comparison')
    if any(r['epoch']!=70 or r['seed']!=0 or r['checkpoint_selection']!='last' for r in rows):
        raise ValueError('Only final epoch 70, seed 0 checkpoints are comparable here')
    if data['rooms']!=68 or data['evaluated_points']!=78649818:raise ValueError('Evaluation coverage differs')
    root=args.output_dir;root.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#0f172a',
                         'svg.fonttype':'none','pdf.fonttype':42})
    colors={'Scratch FP32':'#94a3b8','Baseline':'#2563eb','Joint':'#16a34a'}
    names=[r['method'] for r in rows];yy=np.arange(len(rows));palette=[colors.get(n,'#64748b') for n in names]
    fig,axes=plt.subplots(1,2,figsize=(12.2,6.2),sharey=True)
    fig.suptitle('25% labeled rooms: final-epoch method comparison',fontsize=18,fontweight='bold',y=1.04)
    fig.text(.5,.975,'FP32  |  seed 0  |  epoch 70  |  Area 5: all 68 rooms and 78,649,818 points',ha='center',color='#475569')
    fig.legend(handles=[Patch(color=colors['Scratch FP32'],label='Scratch'),Patch(color=colors['Baseline'],label='Baseline'),
        Patch(color=colors['Joint'],label='Joint'),Patch(color='#64748b',label='Other alignment methods')],
        loc='upper center',bbox_to_anchor=(.5,.945),ncol=4,frameon=False)
    for ax,key,title,limit,digits in zip(axes,['miou','accuracy'],['mIoU across 13 classes','Point accuracy'],[50,100],[3,2]):
        values=[r[key]*100 for r in rows];bars=ax.barh(yy,values,height=.64,color=palette)
        ax.bar_label(bars,labels=[f'{v:.{digits}f}%' for v in values],padding=5,fontsize=10,fontweight='bold')
        ax.set_xlim(0,limit);ax.set_xlabel('Score (%)');ax.set_title(title,fontsize=13,pad=12)
        ax.grid(axis='x',color='#e2e8f0');ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
        ax.spines[['left','bottom']].set_color('#cbd5e1')
    axes[0].set_yticks(yy,names);axes[0].invert_yaxis()
    for tick in axes[0].get_yticklabels():
        if tick.get_text() in ['Baseline','Joint']:tick.set_fontweight('bold')
    baseline=next(r for r in rows if r['method']=='Baseline');joint=next(r for r in rows if r['method']=='Joint')
    fig.text(.5,.005,f"Joint − Baseline: +{(joint['miou']-baseline['miou'])*100:.2f} pp mIoU; +{(joint['accuracy']-baseline['accuracy'])*100:.2f} pp point accuracy.",ha='center',color='#166534',fontweight='bold')
    fig.text(.5,-.035,'Distilled methods: distillation 47 → fine-tuning 70. Scratch: supervised training 70. All use model_last.pth.',ha='center',color='#475569',fontsize=9)
    fig.tight_layout(rect=[0,.06,1,.89]);save(fig,root,'methods_final_epoch_comparison')

    classes=data['class_names'];values=np.array([[r['per_class_iou'][c]*100 for c in classes] for r in rows])
    fig,ax=plt.subplots(figsize=(13.8,5.5));picture=ax.imshow(values,vmin=0,vmax=100,cmap='cividis',aspect='auto')
    ax.set_xticks(range(len(classes)),classes,rotation=35,ha='right');ax.set_yticks(yy,names)
    for i in range(len(rows)):
        for j in range(len(classes)):
            ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',fontsize=9,color='white' if values[i,j]<55 else '#111827')
    ax.set_title('Final-epoch per-class IoU (%)',fontsize=17,fontweight='bold',pad=18)
    fig.colorbar(picture,ax=ax,fraction=.025,pad=.02,label='IoU (%)')
    fig.text(.5,-.01,'Rows follow the same ascending-mIoU order as the comparison figure. FP32, seed 0, final epoch 70.',ha='center',color='#475569',fontsize=9)
    fig.tight_layout();save(fig,root,'methods_final_epoch_per_class')
    with (root/'methods_final_epoch_scores.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(['method','distill_epochs','final_epoch','seed','mIoU_percent','point_accuracy_percent','checkpoint'])
        for r in rows:writer.writerow([r['method'],r['distill_epochs'],r['epoch'],r['seed'],f"{r['miou']*100:.6f}",f"{r['accuracy']*100:.6f}",r['checkpoint']])
    with (root/'methods_final_epoch_per_class.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(['method','mIoU_percent',*classes])
        for r in rows:writer.writerow([r['method'],f"{r['miou']*100:.6f}",*[f"{r['per_class_iou'][c]*100:.6f}" for c in classes]])
    print(json.dumps(dict(figures=2,methods=7,output=str(root))))


if __name__=='__main__':main()
