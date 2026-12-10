"""Draw the code-native architecture SVG without external rendering dependencies."""
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="790" viewBox="0 0 1200 790" role="img" aria-labelledby="title desc">',
             '<title id="title">Jazz Groove Continuation architecture</title>',
             '<desc id="desc">JazzSAMBA supplies seed audio and supervised targets. A trained Large teacher guides native Small. Only the merged KD200 student is used for inference.</desc>',
             '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L8,3 L0,6" fill="#316759"/></marker></defs>',
             '<rect width="1200" height="790" fill="#f6f8f5"/>',
             '<g font-family="Arial, sans-serif" fill="#203b33">',
             '<text x="48" y="48" font-size="27" font-weight="700">Jazz Groove Continuation</text>',
             '<text x="48" y="78" font-size="17">Teacher adaptation → native Small distillation → local audio continuation</text>']
    def box(x,y,w,h,title,lines,fill='#ffffff'):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="#9bb7aa"/>')
        parts.append(f'<text x="{x+18}" y="{y+30}" font-size="18" font-weight="700">{escape(title)}</text>')
        for i,line in enumerate(lines):
            parts.append(f'<text x="{x+18}" y="{y+57+i*23}" font-size="15">{escape(line)}</text>')
    def arrow(points):
        parts.append(f'<polyline points="{points}" fill="none" stroke="#316759" stroke-width="2" marker-end="url(#arrow)"/>')
    box(48,115,320,110,'JazzSAMBA',['Split by composition, then window','15 s = 5 s seed + 10 s target'])
    box(420,115,330,110,'Frozen audio / text encoders',['EnCodec: 4 × 250 seed tokens','Genre caption → T5 text context'])
    box(800,115,350,110,'Loss supervision',['Recorded continuation: 4 × 500','MIDI / charts → rhythm weights'])
    arrow('368,170 420,170')
    arrow('208,225 208,244 975,244 975,225')
    box(48,285,320,145,'Large teacher',['48 layers · width 2048 · rank-8 LoRA','Mixed output: 3200 steps','Same-loss continuation: +200'], '#e8f1eb')
    box(420,285,330,145,'Native Small student',['24 layers · width 1024 · rank-8 LoRA','200 steps · paired data order','Frozen teacher KL: 0.25, T = 2'], '#e8f1eb')
    box(800,285,350,145,'Shared training losses',['Rhythm-weighted continuation CE','0.1 KL to pretrained model','Intermittent 0.1 loudness loss'])
    arrow('500,225 500,260 208,260 208,285')
    arrow('585,225 585,285')
    arrow('368,358 420,358')
    arrow('975,225 975,285')
    arrow('800,358 750,358')
    parts.append('<text x="48" y="471" font-size="15">Next-onset and separate-stem teachers are ablations; they are not the teacher lineage used for KD200.</text>')
    parts.append('<path d="M48,500 H1150" stroke="#b6c8bc"/>')
    parts.append('<text x="48" y="540" font-size="22" font-weight="700">Deployment · KD200 only</text>')
    box(48,570,245,120,'5-second recorded mix',['32 kHz mono input','Encode with frozen EnCodec'])
    box(355,570,370,120,'Merged FP16 MusicGen Small',['Generate 500 new codec frames','Temperature 1.00 / 0.90 · fixed seed'])
    box(790,570,360,120,'10-second continuation WAV',['Frozen EnCodec decodes audio','Local Python → Max for Live'])
    arrow('293,630 355,630')
    arrow('725,630 790,630')
    arrow('585,430 585,455 770,455 770,554 540,554 540,570')
    parts.append('<text x="48" y="744" font-size="15">Training targets and future chart/MIDI labels supervise losses; they never enter inference conditioning.</text>')
    parts.append('</g></svg>')
    (ROOT/'docs/figures/architecture.svg').write_text('\n'.join(parts)+'\n')

if __name__ == '__main__':
    main()
