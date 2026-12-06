"""Build the exact tool curriculum and mixed training split from the released legal rows."""
import argparse
import hashlib
import json
from pathlib import Path
import random

TRAIN = [
 ('index_herbarium','specimen','store the herbarium specimen','catat spesimen herbarium','fern'),
 ('set_weave_count','threads','set the loom thread count to','atur jumlah benang menjadi',17),
 ('reserve_observatory','dome','reserve the observatory dome','pesan kubah observatorium','zenith'),
 ('mark_tide_chart','coast','mark the tide chart for','tandai peta pasang surut untuk','inlet'),
 ('tally_lanterns','quantity','record this lantern count','catat jumlah lentera ini',28),
 ('choose_glaze','finish','choose the ceramic glaze','pilih glasir keramik','matte'),
 ('file_leaf_press','folio','file this pressed leaf under folio','simpan daun kering pada folio','moss'),
 ('wind_metronome','tempo','set the metronome tempo to','atur tempo metronom menjadi',65),
 ('stamp_atlas','plate','stamp the atlas plate','cap lembar atlas','delta'),
 ('label_pigment','tint','label a pigment batch with tint','beri label kelompok pigmen dengan warna','ochre'),
 ('set_lens_angle','degrees','set the lens angle to','atur sudut lensa menjadi',33),
 ('rack_pottery','shelf','store fired pottery on shelf','simpan keramik pada rak','kiln'),
 ('sort_pattern','motif','file the textile pattern by motif','arsipkan pola tekstil menurut motif','wave'),
 ('count_seedlings','count','record this seedling count','catat jumlah bibit ini',18),
 ('tag_meteorite','sample','assign this meteorite sample tag','beri label sampel meteorit','basalt'),
 ('register_sonata','movement','register sonata movement number','daftarkan nomor bagian sonata',4),
]
INSTRUCTIONS = [
 'Choose one listed operation. Reply with only a JSON object containing name and arguments.',
 'Use the available tools to satisfy the request. Output the single call as raw JSON with keys "name" and "arguments".',
 'A program will parse your response as JSON. Return the selected tool name under name and its parameters under arguments.',
 'Pilih satu fungsi yang sesuai. Kembalikan hanya objek JSON dengan kunci name dan arguments.',
]
def encode(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def save(path,rows):path.write_text(''.join(encode(x)+'\n' for x in rows))
def make():
    rng=random.Random(61026);output=[]
    for round_id in range(12):
        for index,(fn,key,en,idn,example) in enumerate(TRAIN):
            others=rng.sample([r for r in TRAIN if r[0]!=fn],2)
            choices=[TRAIN[index],*others];rng.shuffle(choices)
            options=' | '.join(f'{f}({k}:{"integer" if isinstance(v,int) else "string"})' for f,k,_,_,v in choices)
            value=example+round_id*3 if isinstance(example,int) else example+'-'+str(31+round_id)
            j=(index+round_id)%4
            query=(idn if j==3 else en)+' '+str(value)+'.'
            answer=json.dumps({'name':fn,'arguments':{key:value}},ensure_ascii=False,separators=(',',':'))
            output.append({'messages':[{'role':'system','content':INSTRUCTIONS[j]+' '+options},
                                       {'role':'user','content':query},{'role':'assistant','content':answer}]})
    return output
def main(directory):
    base=[json.loads(l) for l in (directory/'legal-train.jsonl').read_bytes().splitlines()]
    extra=make(); assert len({encode(z) for z in extra})==len(extra)==192
    save(directory/'tool-train.jsonl',extra)
    mixed=base+extra;random.Random(42).shuffle(mixed)
    save(directory/'train.jsonl',mixed)
    for name in ('legal-train.jsonl','tool-train.jsonl','train.jsonl'):
        p=directory/name;print(name,len(p.read_bytes().splitlines()),hashlib.sha256(p.read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',nargs='?',type=Path,default=Path(__file__).resolve().parent);main(p.parse_args().directory)
