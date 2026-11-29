"""Update the requested report from verified full-area last-checkpoint metrics."""
from pathlib import Path
import json
import re
import shutil
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

DOWNLOADS=Path.home()/'Downloads'
OUT=DOWNLOADS/'pix2point_midterm_updated'
FIG=OUT/'figures'
FIG.mkdir(parents=True,exist_ok=True)
data=json.loads((OUT/'report-full-area-data.json').read_text())['results']
records={(r['method'],r['label_percent']):r for r in data}
order=sorted({r['method'] for r in data},key=lambda m:records[m,100]['miou'])
names={'scratch':'Scratch','baseline':'Basic DINOv2 distillation','random':'Random',
       'consistency':'Consistency','bilinear':'Bilinear','patch_reliability':'Patch reliability','joint':'Joint'}
short=['ceiling','floor','wall','beam','column','window','door','table','chair','sofa','bookcase','board','clutter']
classes=short
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False})


def save(fig,name):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(FIG/(name+'.png'),dpi=220,bbox_inches='tight')
    plt.close(fig)


def plots():
    fig,axs=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
    y=np.arange(len(order));width=.34
    for ax,metric,title in zip(axs,['miou','oa'],['Mean intersection over union','Overall point accuracy']):
        for budget,offset,color in [(25,-width/2,'#64748b'),(100,width/2,'#2563eb')]:
            values=[records[m,budget][metric]*100 for m in order]
            ax.barh(y+offset,values,height=width,color=color,label=f'{budget}% labeled rooms')
            for yy,v in zip(y+offset,values):ax.text(v+.12,yy,f'{v:.2f}',va='center',fontsize=8)
        ax.set_title(title);ax.set_xlabel('Percent');ax.set_xlim(0,max(records[m,100][metric]*100 for m in order)+7)
        ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    axs[0].set_yticks(y,[names[m] for m in order]);axs[0].invert_yaxis()
    handles,labels=axs[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,fontsize=9,bbox_to_anchor=(.59,-.035))
    fig.suptitle('S3DIS Area 5: final epoch 70, FP32, seed 0',fontsize=13)
    fig.tight_layout();save(fig,'full_area_label_budget_results')

    fig,axs=plt.subplots(2,1,figsize=(12,7.8),sharex=True,layout='constrained')
    for ax,budget in zip(axs,[25,100]):
        values=np.array([[records[m,budget]['per_class_iou'][c]*100 for c in classes] for m in order])
        im=ax.imshow(values,vmin=0,vmax=100,cmap='Blues',aspect='auto')
        for i in range(7):
            for j in range(13):ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if values[i,j]>58 else '#172554')
        ax.set_yticks(range(7),[names[m] for m in order]);ax.set_title(f'{budget}% labeled training rooms')
    axs[-1].set_xticks(range(13),short,rotation=35,ha='right')
    fig.colorbar(im,ax=axs,shrink=.8,label='Class IoU (%)');save(fig,'full_area_per_class')

    fig,axs=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    colors=plt.cm.tab10(np.linspace(0,.9,7))
    for color,m in zip(colors,order):
        rows=records[m,100]['validation_history']
        for ax,key in zip(axs,['miou','oa']):
            ax.plot([r['epoch'] for r in rows],[r[key]*100 for r in rows],marker='o',ms=3,lw=1.4,color=color,label=names[m])
    for ax,title in zip(axs,['Sampled-block validation mIoU','Sampled-block validation OA']):
        ax.set_title(title);ax.set_xlabel('Saved checkpoint epoch');ax.set_ylabel('Percent');ax.set_xticks(range(10,71,10));ax.grid(alpha=.2)
    axs[1].legend(fontsize=7,loc='lower right')
    save(fig,'full_area_checkpoint_validation')

    fig,ax=plt.subplots(figsize=(11,3.2));ax.axis('off');ax.set_xlim(0,11);ax.set_ylim(0,3.2)
    boxes=[(.15,1.1,2.15,1.5,'Registered RGB + depth\nFrozen DINOv2-S\n37 x 37 x 384 features'),
           (2.8,1.1,2.4,1.5,'Point--image projection\nTarget policy / aggregation\n199 training rooms'),
           (5.7,1.1,2.2,1.5,'Stage 1: DGCNN\nCosine distillation\n47 epochs, no labels'),
           (8.4,1.1,2.4,1.5,'Stage 2: DGCNN\n25% / 100% labeled rooms\nCross-entropy, 70 epochs')]
    for x,y,w,h,label in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08',facecolor='#eff6ff',edgecolor='#2563eb'))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=9)
    for start,end in [(2.38,2.68),(5.28,5.58),(7.98,8.28)]:ax.annotate('',xy=(end,1.85),xytext=(start,1.85),arrowprops={'arrowstyle':'->','lw':1.5})
    ax.text(5.5,.35,'Final benchmark: model_last.pth, epoch 70; all 68 Area 5 rooms; XYZRGB only at inference',ha='center',fontsize=10)
    save(fig,'pipeline_full_area')

    fig,ax=plt.subplots(figsize=(11,4.5));ax.axis('off');ax.set_xlim(0,11);ax.set_ylim(0,4.5)
    labels=['XYZRGB\n(B, 6, 4096)','EdgeConv 1\n64 channels','EdgeConv 2\n64 channels','EdgeConv 3\n64 channels']
    for i,label in enumerate(labels):
        x=.3+i*2.7;ax.add_patch(FancyBboxPatch((x,2.6),2.1,1.1,boxstyle='round,pad=.08',facecolor='#eff6ff',edgecolor='#2563eb'));ax.text(x+1.05,3.15,label,ha='center',va='center')
        if i<3:ax.annotate('',xy=(x+2.57,3.15),xytext=(x+2.18,3.15),arrowprops={'arrowstyle':'->'})
    ax.text(5.5,2.05,'Concatenate local outputs: (B, 192, 4096); k = 20',ha='center')
    ax.text(5.5,1.35,'Global descriptor (1024 channels) + local features (192 channels)\nPointwise MLP: 1216 -> 512 -> 256',ha='center',va='center',bbox={'facecolor':'#f1f5f9','edgecolor':'#94a3b8','pad':9})
    ax.text(5.5,.35,'Distillation: 256 -> 384 projection     |     Segmentation: dropout 0.5, 256 -> 13 classifier',ha='center')
    save(fig,'dgcnn_full_area')


def marked(value,values):
    ranks=sorted(set(values),reverse=True);text=f'{value:.2f}'
    if value==ranks[0]:return r'\textbf{'+text+'}'
    if len(ranks)>1 and value==ranks[1]:return r'\underline{'+text+'}'
    return text


def main_table():
    rows=[]
    for m in order:
        vals=[]
        for budget in [25,100]:
            for metric in ['miou','oa']:
                vals.append(marked(records[m,budget][metric]*100,[records[k,budget][metric]*100 for k in order]))
        rows.append(names[m]+' & '+' & '.join(vals)+r' \\')
    return r'''\begin{table}[htbp]
  \caption{Full-Area-5 evaluation (68 rooms; 78,649,818 original points). All scores are percentages from the final epoch-70 checkpoint, FP32, seed 0. Bold and underlined entries are the best and second-best values in each column. Rows follow increasing 100\%-label mIoU. Validation timing differs across label budgets (Sec.~\ref{sec:settings}).}
  \label{tab:main}
  \centering\small
  \begin{tabular}{lrrrr}
    \toprule
    & \multicolumn{2}{c}{25\% labels (51 rooms)} & \multicolumn{2}{c}{100\% labels (204 rooms)} \\
    Method & mIoU & OA & mIoU & OA \\
    \midrule
'''+ '\n'.join(rows)+r'''
    \bottomrule
  \end{tabular}
\end{table}
'''


def perclass_tables():
    blocks=[]
    for budget in [25,100]:
        rows=[]
        for m in order:
            vals=[marked(records[m,budget]['per_class_iou'][c]*100,[records[k,budget]['per_class_iou'][c]*100 for k in order]) for c in classes]
            rows.append(names[m]+' & '+' & '.join(vals)+r' \\')
        blocks.append(r'\begin{table}[htbp]'+'\n'+r'\centering\scriptsize\setlength{\tabcolsep}{3pt}'+'\n'+
            r'\caption{Class IoU (\%) with '+str(budget)+r'\% labeled rooms. All models use their final epoch-70 checkpoint and all original Area-5 points. Method order matches Table~\ref{tab:main}; best/second-best per class are bold/underlined.}'+'\n'+
            r'\label{tab:perclass'+str(budget)+'}\n'+(r'\label{tab:perclass}'+'\n' if budget==25 else '')+
            r'\resizebox{\linewidth}{!}{\begin{tabular}{l'+13*'r'+'}\n'+r'\toprule'+'\n'+
            'Method & '+' & '.join(['ceil.','floor','wall','beam','col.','wind.','door','table','chair','sofa','bookc.','board','clutter'])+r' \\'+'\n'+r'\midrule'+'\n'+
            '\n'.join(rows)+'\n'+r'\bottomrule\end{tabular}}'+'\n'+r'\end{table}')
    return '\n\n'.join(blocks)


def replace_between(text,start,end,replacement):
    a=text.index(start);b=text.index(end,a)
    return text[:a]+replacement+'\n\n'+text[b:]


def update_sources():
    main_path=DOWNLOADS/'midterm (1).tex';app_path=DOWNLOADS/'pix2point_midterm_appendix.tex'
    text=main_path.read_text(encoding='utf-8')
    if text.startswith('e\\documentclass'):text=text[1:]
    text=text.replace(r'\usepackage{graphicx}',r'\usepackage{graphicx}'+'\n'+r'\graphicspath{{figures/}{pix2point_midterm_updated/figures/}}')
    abstract=r'''\begin{abstract}
We investigate whether image-derived feature distillation improves indoor 3D semantic segmentation with limited labeled rooms. A frozen DINOv2-S teacher supplies point-level targets to a DGCNN student, followed by supervised fine-tuning. We extend the Area-3 pilot to the complete S3DIS training Areas 1, 2, 3, 4, and 6: 199 rooms provide valid distillation targets, and fine-tuning uses either 51 (25\%) or 204 (100\%) labeled rooms. All final results use epoch-70 checkpoints and the 68 Area-5 rooms (78.65M points). Basic DINOv2 distillation reaches 42.35\%/46.22\% mIoU at the two label budgets, versus 38.47\%/44.40\% for scratch training. Among five patch-alignment policies, Joint is strongest at 25\% (43.79\%) and Consistency at 100\% (46.55\%). These are single-seed results; differing validation schedules make the cross-budget comparison descriptive rather than a strict one-factor ablation.
\end{abstract}'''
    text=replace_between(text,r'\begin{abstract}',r'\section{Introduction and Motivation}',abstract)
    text=text.replace('Each visible S3DIS point takes the feature of the patch it projects to; features from valid views are averaged into one target per point.',
        'In the basic target policy, each visible S3DIS point receives a bilinearly interpolated image feature; raw view features are averaged and the resulting target is L2-normalised. The five extensions change patch sampling, view selection, or aggregation weights.')
    text=text.replace('We test it using 25\\% of labelled training rooms.','We evaluate both 25\\% and 100\\% labeled-room budgets with a shared label-free distillation pool.')
    text=text.replace('figures/pipeline.png','pipeline_full_area.pdf').replace('motivating 1,024-point blocks.','motivating bounded 4,096-point blocks in the current experiments.').replace('$N=1024$','$N=4096$')
    text=text.replace('Two-stage pipeline. (a) Frozen DINOv2-S features provide point-level distillation targets; (b) the student is fine-tuned for 13-class segmentation; (c) inference uses XYZRGB alone.',
        'Expanded training pipeline: frozen image features and registered observations define per-point targets; DGCNN is distilled without labels and then fine-tuned with either labeled-room budget. Final inference uses XYZRGB alone.')
    text=replace_between(text,r'\textbf{Datasets and splits.}',r'\textbf{Point identity and correspondence.}',r'''\textbf{Dataset and split.} S3DIS v1.2~\cite{armeni2016s3dis} contains 272 rooms across six Areas and 13 semantic classes. Stanford 2D-3D-S~\cite{armeni2017joint} supplies registered images, depth, and camera poses. The current protocol uses all 204 rooms in Areas 1, 2, 3, 4, and 6 as the training pool. The seed-0 labeled-room subsets contain 51 rooms (25\%) and 204 rooms (100\%). Distillation is independent of the label budget and uses the same 199 training rooms with valid teacher observations; five training rooms lack registered views. Area 5 (68 rooms) is excluded from optimization and supplies sampled-block validation and final full-room evaluation. Thus there is no additional independent test split beyond Area 5.''')
    text=text.replace('within 0.1~m.','within 0.2~m.')
    text=replace_between(text,r'\textbf{Teacher targets.}',r'\subsection{Evaluation Metrics and Losses}',r'''\textbf{Teacher targets.} Images are resized to $518\times518$ and ImageNet-normalised. Frozen DINOv2-S produces $37\times37$ patch maps with 384 channels. The basic policy bilinearly samples raw maps, averages all valid same-room observations, and normalises the per-point mean. The extensions use the explicitly defined policies in Sec.~\ref{sec:policies}. Caches retain original point IDs, validity masks, view counts, and source hashes. Only valid observations contribute to distillation; held-out Area-5 rooms are not used for student pretraining.''')
    text=text.replace('We also report per-class IoU and overall point accuracy.',r'We also report per-class IoU and overall point accuracy (OA), $\mathrm{OA}=\sum_c TP_c / N_{\mathrm{points}}$. Unlike mIoU, OA weights points equally and can be dominated by frequent classes.')
    text=replace_between(text,r'\subsection{Experimental Depth and Iteration}',r'\section{Baseline and Extensions}',r'''\subsection{Experimental Settings}
\label{sec:settings}
All main experiments use DGCNN ($k=20$), 4,096 points per block, batch size 8, FP32, and training/subset seed 0 on one A100 GPU per process. AdamW uses learning rate $10^{-3}$, weight decay $10^{-4}$, cosine decay to $10^{-5}$, and gradient clipping at 1. Distillation lasts 47 epochs with 1,632 updates per epoch. Supervised training lasts 70 epochs, with 408 updates per epoch at 25\% labels and 1,632 at 100\%. Scratch and distilled models share the supervised architecture and optimizer; only encoder initialization differs. Full Area-5 evaluation covers every original point once, in fragments of at most 4,096 points.

For 25\% labels, 1,360 fixed validation blocks are evaluated after every epoch. For 100\%, training completes before saved epochs 10, 20, 30, 40, 50, 60, and 70 are validated on the same block protocol. The training horizon and cosine schedule remain 70 epochs. Every reported benchmark score uses \texttt{model\_last.pth} at epoch 70, never validation-selected best checkpoints. Validation timing can affect random-number consumption, so the label-budget comparison is not claimed as a strictly controlled one-variable ablation. The 47/70-epoch horizons are runtime presets, not a demonstrated convergence optimum.''')
    policies=r'''\subsection{Patch-Alignment Policies}
\label{sec:policies}
Basic DINOv2 distillation is the project's cached DGCNN reference, not a published D-DITR score. Five target policies reuse the frozen teacher maps and registered observations. Student architecture, loss, and the within-budget training settings are shared.
\begin{table}[htbp]
\centering\small
\caption{Target construction policies. ``Direct'' assigns the containing patch. All policies produce a final L2-normalised target.}
\label{tab:policies}
\resizebox{\linewidth}{!}{\begin{tabular}{llll}
\toprule
Policy & Patch sampling & Observation selection & Aggregation \\
\midrule
Basic DINOv2 distillation & Raw bilinear & All valid same-room views & Uniform mean \\
Random & Direct, unit patch tokens & At most 4; seed 0 & Uniform mean \\
Consistency & Direct, unit patch tokens & Cosine consistency $\geq 0.5$ & Uniform mean \\
Bilinear & Unit tokens, interpolated view normalised & All valid same-room views & Uniform mean \\
Patch reliability & Direct, unit patch tokens & All valid same-room views & Patch-center weights \\
Joint & Direct, unit patch tokens & All valid same-room views & Patch-center $\times$ depth weights \\
\bottomrule
\end{tabular}}
\end{table}
Consistency compares each unit observation with the normalised mean direction and retains the most consistent view if none passes the threshold. Patch reliability decreases linearly with distance to the assigned patch center. Joint multiplies this score by $\max(0,1-|\Delta d|/0.2\,\mathrm{m})$, where $\Delta d$ is the depth residual. Here ``Joint'' means joint reliability weighting, not simultaneous teacher--student training. The extension policies also use their recorded legacy coordinate/normalisation convention; in particular, Bilinear is not a one-operation addition to the basic raw-feature policy. These are complete policy comparisons, not isolated component ablations.
'''
    text=text.replace(r'\subsection{Implementation}',policies+'\n'+r'\subsection{Implementation}',1)
    text=text.replace('The integrated suite has 59 passing tests (six data-dependent tests skipped).','The current launcher, deferred-validation, and final-checkpoint checks pass 91 tests; these are software checks, not additional segmentation experiments.')
    quantitative=r'''\section{Results and Analysis}
\subsection{Full-Area-5 Quantitative Results}
'''+main_table()+r'''
\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{full_area_label_budget_results.pdf}
\caption{Final epoch-70 performance on the complete Area-5 point clouds. Gray/blue bars show 25\%/100\% labeled-room training. These values are full-room benchmark metrics, not sampled-block validation scores.}
\label{fig:curves}
\end{figure}

\textbf{Basic distillation versus scratch.} With 25\% labels, basic distillation improves mIoU from 38.47\% to 42.35\% (+3.88 percentage points); at 100\%, it improves from 44.40\% to 46.22\% (+1.81 points). These comparisons use the same final training horizon within each label budget and no best-checkpoint selection.

\textbf{Patch-alignment policies.} Joint reaches 43.79\% mIoU at 25\% labels, +1.44 points above basic distillation and +5.32 above scratch. At 100\%, Consistency is strongest at 46.55\%, +0.33 above basic distillation and +2.14 above scratch; Joint reaches 46.28\%. Basic distillation has the highest 100\% OA (81.77\%). Consequently, Joint does not dominate across label budgets, and the small 100\% differences require repeated seeds before claiming a robust improvement.

\textbf{Across label budgets.} Every method has higher measured mIoU at 100\% labels. These paired outcomes describe the completed runs; the changed validation timing prevents attributing all changes solely to label percentage. Both budgets reuse the same distillation pool, and 100\% denotes all labeled training rooms, not the held-out Area-5 rooms.

\subsection{Class-Level and Checkpoint Analysis}
\label{sec:errors}
Appendix~\ref{app:results} reports class IoU for every method at both budgets and the saved-checkpoint validation trajectories for 100\%. All class-level results use the same original-point coverage and epoch-70 selection rule as Table~\ref{tab:main}. Sampled-block validation and full-room evaluation use different sampling protocols and must not be compared as identical metrics. The earlier Area-3 PCA, single-room predictions, and selected-best-epoch confusion statistics are excluded from this updated evaluation because they belong to the pilot protocol.
'''
    text=replace_between(text,r'\section{Preliminary Results and Analysis}',r'\section{Discussion and Limitations}',quantitative)
    text=replace_between(text,r'\section{Discussion and Limitations}',r'\section{Team Contributions and GitHub}',r'''\section{Discussion and Limitations}
The expanded experiments cover all declared S3DIS training Areas and evaluate all Area-5 points. They support a benefit from basic image-feature distillation over scratch training at both label budgets. Policy rankings change with label availability, and each condition has only one seed. Validation timing differs across budgets, the basic and extension target conventions differ, and Area 5 is shared between validation and final reporting. Thus neither a clean one-factor label-budget effect nor generalisation to another dataset is established. Thin structures, missing views, and coarse teacher patches remain potential limitations.

\section{Future Directions}
Repeat the methods with multiple matched seeds, identical validation timing, and explicitly harmonised target-coordinate and normalisation conventions. Use a separate validation split when an untouched final test is required. These controls are needed to determine whether small improvements over basic distillation persist. Further datasets and student architectures would test generality beyond this S3DIS/DGCNN setting.''')
    old_start='ran the end-to-end distillation pilot on 2D-3D-S Area~3:'
    a=text.index(old_start);b=text.index(r'\noindent\textbf{Sriram Srini:}',a)
    text=text[:a]+r'''ran the initial Area-3 distillation pilot and expanded the experiments to all declared S3DIS training Areas; implemented and evaluated Random, Consistency, Bilinear, Patch reliability, and Joint target policies alongside scratch and basic distillation; ran 25\%/100\% labeled-room experiments, verified final-checkpoint evaluation on all Area-5 points, and produced the updated result tables, per-class figures, and saved-checkpoint validation analysis.

'''+text[b:]

    appendix=app_path.read_text(encoding='utf-8').replace('figures/dgcnn.png','dgcnn_full_area.pdf').replace('used in the pilot ($N=1024$','used in the expanded experiments ($N=4096$')
    appendix=appendix.replace('Only encoder weights are saved after distillation and loaded strictly into the fine-tuning model.','Full training checkpoints are retained; only encoder weights are transferred strictly from distillation into the fine-tuning model.')
    appendix=appendix.replace('The integrated suite reports 59 passed and six skipped tests requiring the server-side data cache.','The current launcher, deferred-validation, and final-checkpoint suite passes 91 tests. Final-score checks also verify the recorded checkpoint SHA256, epoch 70, seed 0, all 68 Area-5 rooms, and complete coverage of 78,649,818 original points.')
    appendix=appendix[:appendix.index(r'\section{Additional Results and Visual Diagnostics}')]+r'''\section{Full-Area Results and Validation Diagnostics}
\label{app:results}
The following tables replace the pilot's 42-room validation results. Scores are computed from all original Area-5 points at epoch 70; they are neither best-validation scores nor averages over the last epochs. The method ordering is identical in the two label budgets and in the main table.
'''+perclass_tables()+r'''

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{full_area_per_class.pdf}
\caption{Class IoU for all seven methods at the two label budgets. Both panels use the same color scale, class order, and method order. Values correspond to the epoch-70, full-Area-5 tables.}
\label{fig:perclassfull}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{full_area_checkpoint_validation.pdf}
\caption{100\%-label sampled-block validation of saved checkpoints 10--70, evaluated after training finished. Each curve has seven measured checkpoints. These validation scores are not the full-Area-5 benchmark scores. The final benchmark always uses epoch 70, regardless of the largest validation value.}
\label{fig:checkpointvalidation}
\end{figure}

\textbf{Validation protocol.} Each checkpoint uses the same 1,360 validation blocks, seed 0, batch size 2, and FP32 inference. Validation metrics are reset between checkpoints. A global evaluation lock serialises checkpoint validation and full-room inference. The model is restored to the epoch-70 weights after validation; the final checkpoint file is not overwritten by an earlier epoch.

\textbf{Interpretation.} Basic distillation already uses bilinear sampling of raw teacher maps, whereas the Bilinear extension samples normalised tokens and normalises each interpolated observation before aggregation. The other extensions use containing-patch assignment with normalised tokens. Patch reliability and Joint alter aggregation weights; Joint additionally uses registered-depth agreement. Coordinate and normalisation conventions are recorded with each policy, so these results compare implemented policies rather than clean single-component ablations.

\textbf{Coverage and reproducibility.} Distillation uses the same 199 cache-valid training rooms for both label budgets; semantic fine-tuning uses 51 or 204 rooms. Five training rooms without registered observations do not contribute distillation targets. Final evaluation covers all 68 held-out Area-5 rooms and all 78,649,818 original points. Checkpoint receipts record the last-checkpoint policy, epoch, seed, and SHA256; run logs and machine-readable scores are retained. No pilot room-level picture or selected-epoch confusion percentage is carried forward as evidence for these new runs.
'''
    for target,content in [(main_path,text),(app_path,appendix)]:
        target.write_text(content,encoding='utf-8')
        (OUT/target.name).write_text(content,encoding='utf-8')
    shutil.copy2(Path.home()/'Documents/pix2point/overleaf/neurips_2019.sty',OUT/'neurips_2019.sty')
    print('UPDATED_SOURCES',main_path,app_path)


if __name__=='__main__':
    plots();update_sources();print('REPORT_FIGURES_READY',OUT)
