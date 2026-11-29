"""Plot a descriptive comparison while exposing the changed evaluation protocol."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True);args=parser.parse_args()
    d=json.loads(args.input.read_text());old={r['method']:r for r in d['historical_results']}
    new={r['method']:r for r in d['current_results']};order=sorted(new,key=lambda n:new[n]['miou'])
    assert set(old)==set(new) and all(r['checkpoint_selection']=='last' for r in [*old.values(),*new.values()])
    assert all(r['epoch']==30 for r in old.values()) and all(r['epoch']==70 for r in new.values())
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#0f172a','svg.fonttype':'none'})
    fig=plt.figure(figsize=(13.8,10.6));grid=fig.add_gridspec(2,2,height_ratios=[3.8,2.6],hspace=.34)
    axes=[fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1])];tableax=fig.add_subplot(grid[1,:]);tableax.axis('off')
    fig.suptitle('Historical Area 3 pretraining vs current multi-area benchmark',fontsize=18,fontweight='bold',y=.99)
    fig.text(.5,.953,'25% labeled rooms in both cohorts  |  last checkpoints  |  FP32  |  seed 0  |  different protocols',ha='center',color='#475569',fontsize=11)
    colors=['#94a3b8','#2563eb'];yy=np.arange(len(order));height=.32
    for ax,key,title,limit in zip(axes,['miou','accuracy'],['mIoU across 13 classes (%)','Point accuracy (%)'],[50,100]):
        for source,offset,color in [(old,-height/2,colors[0]),(new,height/2,colors[1])]:
            values=[source[name][key]*100 for name in order]
            bars=ax.barh(yy+offset,values,height=height,color=color)
            ax.bar_label(bars,labels=[f'{v:.2f}' for v in values],padding=4,fontsize=9,fontweight='bold')
        ax.set_yticks(yy,[n+'*' if n=='Baseline' else n for n in order]);ax.invert_yaxis()
        ax.set_xlim(0,limit);ax.set_xlabel('Score (%)');ax.set_title(title,fontsize=13,pad=12)
        ax.grid(axis='x',color='#e2e8f0');ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
        ax.spines[['left','bottom']].set_color('#cbd5e1')
    fig.legend(handles=[Patch(color=colors[0],label='Historical: last epoch 30; 42 validation rooms'),
                        Patch(color=colors[1],label='Current: last epoch 70; 68 Area 5 rooms')],
               loc='upper center',bbox_to_anchor=(.5,.927),ncol=2,frameon=False,fontsize=10)
    h=d['historical_protocol'];c=d['current_protocol'];teacher='/'.join(map(str,h['usable_teacher_rooms']))
    cells=[['Teacher pretraining','Area 3: '+teacher+' usable rooms','Areas 1–4 & 6: 199 usable rooms'],
           ['Labeled fine-tuning rooms','41 of 162 training-pool rooms','51 of 204 training-pool rooms'],
           ['Evaluation set','42 validation rooms; Areas 1–4 & 6','Area 5: 68 rooms'],
           ['Evaluated original points','39,241,568','78,649,818'],
           ['Distillation / supervised epochs','30 / 30','47 / 70'],
           ['Distillation / supervised updates','3,000 / 3,000','76,704 / 28,560'],
           ['Training batch / points per block','4 / 1,024','8 / 4,096'],
           ['Supervised optimizer / LR','Adam; fixed 0.001','AdamW; cosine 0.001 to 0.00001'],
           ['Teacher depth tolerance','0.1 m','0.2 m']]
    table=tableax.table(cellText=cells,colLabels=['Protocol item','Historical Area 3 pretraining','Current multi-area pretraining'],
                       colWidths=[.29,.355,.355],loc='center',cellLoc='left',bbox=[0,0,1,1])
    table.auto_set_font_size(False);table.set_fontsize(10)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor('#e2e8f0');cell.set_linewidth(.6)
        if row==0:cell.set_facecolor('#e2e8f0' if col!=2 else '#dbeafe');cell.set_text_props(weight='bold')
        else:cell.set_facecolor('#f8fafc' if row%2 else 'white')
    fig.text(.5,.051,'Descriptive comparison only: evaluation sets, optimizer schedules, and training budgets differ.',
             ha='center',fontsize=11,color='#9a3412',fontweight='bold')
    fig.text(.5,.024,'* Baseline target differs: historical direct-patch / uniform mean; current raw-bilinear / mean.',
             ha='center',fontsize=9,color='#475569')
    fig.subplots_adjust(left=.14,right=.98,top=.86,bottom=.09,wspace=.34)
    for ext in ['png','svg']:fig.savefig(out/('area3_vs_multi_area_final_epoch.'+ext),dpi=220,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    with (out/'area3_vs_multi_area_final_epoch.csv').open('w',newline='',encoding='utf-8') as stream:
        w=csv.writer(stream);w.writerow(['method','historical_final_epoch','historical_mIoU_percent','historical_accuracy_percent',
            'current_final_epoch','current_mIoU_percent','current_accuracy_percent','historical_source','current_source'])
        for n in order:w.writerow([n,30,f"{old[n]['miou']*100:.6f}",f"{old[n]['accuracy']*100:.6f}",70,
            f"{new[n]['miou']*100:.6f}",f"{new[n]['accuracy']*100:.6f}",old[n]['source_metrics'],new[n]['source_metrics']])
    print(json.dumps(dict(output=str(out/'area3_vs_multi_area_final_epoch.png'),methods=len(order))))


if __name__=='__main__':main()
