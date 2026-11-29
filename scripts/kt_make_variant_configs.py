"""Keep all full-data schedules identical while changing only teacher policy."""
from pathlib import Path
from patch_alignment.targets import METHODS


def main():
    root=Path(__file__).resolve().parents[1]/'configs_exp/kt_full'
    for method in METHODS:
        for budget in (25,100):
            source=(root/f'label{budget}.env').read_text()
            text=source.replace(f'full-main61549c9-area5-label{budget}',
                                f'full-main61549c9-area5-{method}-label{budget}')
            # label100 transfers the matching policy's label25 pretrained encoder.
            text=text.replace('full-main61549c9-area5-label25',f'full-main61549c9-area5-{method}-label25')
            text=text.replace('/teacher/baseline/','/teacher/'+method+'/')
            text=text.replace('/splits/area5-label',f'/splits/area5-{method}-label')
            target=root/f'{method}{budget}.env'
            if target.exists() and target.read_text()!=text:
                raise FileExistsError(f'Existing config differs: {target}')
            target.write_text(text)


if __name__=='__main__':main()
