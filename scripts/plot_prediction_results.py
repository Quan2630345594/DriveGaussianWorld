"""Export validation curves and horizon-wise RGB scores from preserved JSON artifacts."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',nargs='+',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    reference=None
    for source in args.runs:
        source=Path(source)
        rows=[json.loads(line) for line in (source/'metrics.jsonl').read_text().splitlines()]
        axes[0].plot([r['step'] for r in rows],[r['val_total'] for r in rows],label=source.name)
        metrics=source/'validation_metrics.json'
        if metrics.exists():
            r=json.loads(metrics.read_text())['metrics']
            learned=r['learned_logged_motion'];reference=r['persistence']
            steps=sorted(int(k.split('_')[2]) for k in learned if k.startswith('psnr_step_'))
            axes[1].plot(steps,[learned[f'psnr_step_{i}_db'] for i in steps],marker='o',label=source.name)
    if reference:
        steps=sorted(int(k.split('_')[2]) for k in reference if k.startswith('psnr_step_'))
        axes[1].plot(steps,[reference[f'psnr_step_{i}_db'] for i in steps],marker='x',linestyle='--',label='Persistence')
    axes[0].set(xlabel='Training update',ylabel='Validation reconstruction loss',title='Within-run selection (not cross-model rank)')
    axes[1].set(xlabel='Future step (~0.104 seconds each)',ylabel='PSNR (dB)',title='Validation RGB prediction (higher is better)')
    for ax in axes:
        ax.grid(alpha=.25);ax.legend(fontsize=7)
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=180)
    plt.close(fig)


if __name__=='__main__':main()
