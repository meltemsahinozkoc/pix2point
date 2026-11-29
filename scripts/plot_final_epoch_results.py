"""Render shareable figures using only verified final-epoch evaluation data."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COLORS={'FP32':'#2563eb','AMP':'#d97706'}


def save(fig,directory,name):
    for extension in ['png','svg']:
        fig.savefig(directory/(name+'.'+extension),dpi=220,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#cbd5e1')
    ax.grid(axis='y',color='#e2e8f0',linewidth=.8)
    ax.set_axisbelow(True);ax.tick_params(colors='#334155')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True);args=parser.parse_args()
    data=json.loads(args.input.read_text());out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    if data['checkpoint_selection']!='last' or data['pending'] or len(data['results'])!=4:
        raise ValueError('All four last-checkpoint evaluations must be complete before plotting')
    records={(r['precision'],r['epochs']):r for r in data['results']}
    if set(records)!={(p,e) for p in COLORS for e in [30,70]}:raise ValueError('Missing/duplicated condition')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':13,
        'axes.labelsize':10,'text.color':'#0f172a','svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(11.5,5.1))
    fig.suptitle('Scratch: final-epoch checkpoint comparison',fontsize=18,fontweight='bold',y=1.04)
    fig.text(.5,.96,'25% labels  |  seed 0  |  Area 5: 68 rooms, 78,649,818 points',ha='center',color='#475569')
    x=np.arange(2);width=.30
    for ax,metric,title,limit in zip(axes,['miou','accuracy'],['mIoU across 13 classes','Point accuracy'],[50,100]):
        for offset,precision in [(-width/2,'FP32'),(width/2,'AMP')]:
            values=[records[(precision,e)][metric]*100 for e in [30,70]]
            bars=ax.bar(x+offset,values,width,color=COLORS[precision],label=precision,zorder=3)
            ax.bar_label(bars,labels=[f'{v:.2f}%' for v in values],padding=5,fontweight='bold',fontsize=11)
        ax.set_xticks(x,['Epoch 30','Epoch 70']);ax.set_ylim(0,limit);ax.set_ylabel('Score (%)');ax.set_title(title,pad=16)
        style(ax)
        for i,epoch in enumerate([30,70]):
            delta=(records[('AMP',epoch)][metric]-records[('FP32',epoch)][metric])*100
            ax.text(i,-.14,f'AMP − FP32: {delta:+.2f} pp',transform=ax.get_xaxis_transform(),ha='center',fontsize=9,color='#475569')
    axes[0].legend(frameon=False,loc='upper left')
    fig.text(.5,-.02,'Each score uses model_last.pth at the declared epoch. No best-checkpoint selection.',ha='center',color='#475569',fontsize=10)
    fig.tight_layout(rect=[0,.04,1,.93]);save(fig,out,'scratch_final_epoch_comparison')

    fig,axes=plt.subplots(1,2,figsize=(12,4.9),sharex=True)
    fig.suptitle('Scratch: validation history across every training epoch',fontsize=16,fontweight='bold',y=1.04)
    for history in data['validation_histories']:
        precision=history['precision'];epochs=history['epochs'];rows=history['rows'];xx=[r['epoch'] for r in rows]
        for ax,key in zip(axes,['miou','accuracy']):
            yy=np.array([r[key] for r in rows])*100
            ax.plot(xx,yy,color=COLORS[precision],linestyle='--' if epochs==30 else '-',
                linewidth=1.7,alpha=.85,label=f'{precision}, {epochs}-epoch schedule')
            ax.scatter(xx[-1],yy[-1],color=COLORS[precision],s=36,zorder=5,edgecolors='white',linewidths=.7)
    for ax,title in zip(axes,['Block-validation mIoU (%)','Block-validation point accuracy (%)']):
        style(ax);ax.set_title(title,pad=12);ax.set_xlabel('Training epoch');ax.axvline(30,color='#94a3b8',ls=':',lw=1)
        ax.set_xlim(1,72)
    axes[0].legend(frameon=False,fontsize=9,loc='lower right')
    fig.text(.5,-.02,'Sampled-block validation, not full-Area-5 inference. Dots mark final epochs; curves are unsmoothed.',ha='center',color='#475569',fontsize=9)
    fig.tight_layout();save(fig,out,'scratch_validation_curves')

    classes=data['class_names'];order=[('FP32',30),('AMP',30),('FP32',70),('AMP',70)]
    values=np.array([[records[key]['per_class_iou'][name]*100 for name in classes] for key in order])
    fig,ax=plt.subplots(figsize=(13,4.1));picture=ax.imshow(values,vmin=0,vmax=100,cmap='cividis',aspect='auto')
    ax.set_xticks(range(len(classes)),classes,rotation=35,ha='right')
    ax.set_yticks(range(len(order)),[f'{p} · epoch {e}' for p,e in order])
    for i in range(len(order)):
        for j in range(len(classes)):
            ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',fontsize=9,color='white' if values[i,j]<55 else '#111827')
    ax.set_title('Final-checkpoint per-class IoU (%)',fontsize=17,fontweight='bold',pad=18)
    fig.colorbar(picture,ax=ax,fraction=.025,pad=.02,label='IoU (%)')
    fig.text(.5,-.02,'Same 68 rooms and all 78,649,818 original points for every condition. Values rounded to one decimal.',ha='center',color='#475569',fontsize=9)
    fig.tight_layout();save(fig,out,'scratch_final_epoch_per_class')

    with (out/'scratch_final_epoch_scores.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(['precision','epoch','mIoU_percent','point_accuracy_percent','seed','checkpoint','source_metrics'])
        for key in order:
            r=records[key];writer.writerow([*key,f"{r['miou']*100:.6f}",f"{r['accuracy']*100:.6f}",r['seed'],r['checkpoint'],r['source_metrics']])
    print(json.dumps(dict(output=str(out),figures=3,conditions=4)))


if __name__=='__main__':main()
