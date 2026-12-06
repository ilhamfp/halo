"""Prepare a complete releasable legal curriculum and a controlled tool-format variant."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib, json, random, re, shutil, string

def read(path):return [json.loads(l) for l in path.read_bytes().splitlines()]
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def save(path,rows):path.write_text(''.join(enc(r)+'\n' for r in rows))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
words=re.compile(r"(?<!\w)[^\W\d_]+(?:['’][^\W\d_]+)?(?!\w)",re.UNICODE)
explicit=set("""Mahkamah Pengadilan Agung Konstitusi Indonesia Republik Negeri Tinggi Agama Tata Usaha Negara Pemohon Termohon Tergugat Penggugat Pembanding Terbanding Penuntut Umum Terdakwa Terpidana Pembantah Terbantah Pelawan Terlawan Judex Facti Juris Perkara Konvensi Rekonvensi Eksepsi Provisi Primair Subsidair Obscuur Libel Niet Ontvankelijke Verklaard Put Pdt Pjk Ag PK PUU PHPU DPR DPD DPRD NRI UUD UU KPU MA MK PMK PKPU Bawaslu BAWASLU PSU TPS PPD PPK PPS KPPS ASN NIP SHM PP PN PT BUMN BUMD WIB WITA WIT DPRD KUHP KUHAP KUHPerdata KUHPerdata KUHD ITE HGB APBD APBN PMH PNS OJK HGU BPN PTUN TUN PDT PID HAM SEMA PERMA JPU AHU KPP KPK KIP KPPU BPK UUJN Juncto Jo KUHPer KUH SATPOL Sirekap Panwaslih Panwaslu Kapolri Januari Februari Maret April Mei Juni Juli Agustus September Oktober November Desember Senin Selasa Rabu Kamis Jumat Sabtu Minggu Andaipun Duduk Pertambahan Kerjasama Kena Kepaniteraan Menimbang Mengadili Menyatakan Menetapkan Mengabulkan Namun Terlebih Terhadap Sedangkan Keputusan Pengujian Putusan Dasar Pemeriksaan Kedudukan Kedudukan Hukum Kekuasaan Pendaftaran Pengelolaan Perseroan Badan Kitab Pedoman Peraturan Hasil Komisi Tentang Perubahan Ketenagakerjaan Kredit Jawa Sumatera Indonesia Bali Sulawesi Kalimantan Papua Barat Utara Tengah Selatan Timur Bupati Gubernur Walikota Kabupaten Kota Kecamatan Kelurahan Provinsi Desa Distrik Pilkada Pemilu Wakil Presiden DPR RI Hak Milik Tanah Negara Bukti Nomor Tahun Pasal Ayat Paslon Model Kementerian Kehakiman TSM SHGB PPh PPN PBB""".split())
num_identifier=re.compile(r'(?<!\w)(?:[A-Za-z]{1,7})?\d{7,}[\w./-]*\b')
mixed_id=re.compile(r'(?<!\w)(?=[A-Za-z\d./-]{7,}\b)(?=[A-Za-z\d./-]*\d{4})[A-Z]{1,5}\d[\w./-]+')
property_number=re.compile(r'(?i)(\b(?:SHM|SHGB|Sertipikat|Sertifikat|surat ukur|leter\s+[cC]|persil|girik|bidang|NOP|nomor polisi|nomor rangka|nomor mesin)\s*(?:(?:hak milik|hak guna bangunan|\(SHM\)|tanah)\s*){0,3}(?:(?:Nomor|No\.?|nomer)\s*)?)(\d[\w./-]*)')
address_number=re.compile(r'(?i)(\b(?:RT|RW|Jalan|Gang|Blok)\.?\s+(?:[\w.-]+\s+){0,4}?(?:Nomor\s+|No\.\s*)?)(\d{1,5})(?=\b)')
def alias(i):
    chars=''
    while True:
        chars=string.ascii_uppercase[i%26]+chars;i=i//26-1
        if i<0:return '[rujukan '+chars+']'

def prepare(original,source_index,DATA):
    raw=read(original);index=read(source_index)
    assert len(raw)==len(index)==1522 and sha(original)=='5f5ea724d5f30416d5586dc11fa3d8df83cb622e9ec51aab5dc03ee4b5fc87b6'
    parsed=[json.loads(r['messages'][1]['content']) for r in raw]
    alltext={s for q in parsed for s in [q['claim'],*[p['text'] for p in q['passages']]]}
    counts=Counter(w for s in alltext for w in words.findall(s))
    allow=explicit|{w for w in counts if w[0].isupper() and counts[w.lower()]>=2}
    # All other capitalized entities, including company and geographic names, receive local aliases.
    # Identifiers are masked before words. Repeated parties and records keep one alias within a docket.
    families=defaultdict(list)
    for q in parsed:families[q['document']].extend([q['claim'],*[p['text'] for p in q['passages']]])
    keyed={};forbid=set()
    for d,spans in families.items():
        private=set()
        for s in spans:
            private.update(w.casefold() for w in words.findall(s) if w[0].isupper() and w not in allow and (len(w)>1 or w not in 'IVXLCDM') and not re.fullmatch(r'[IVXLCDM]+',w))
            for pattern in (num_identifier,mixed_id):private.update(m[0].casefold() for m in pattern.finditer(s))
            for pattern in (property_number,address_number):private.update(m[2].casefold() for m in pattern.finditer(s))
        keys=sorted(private);random.Random('alias-v2|'+d).shuffle(keys)
        keyed[d]={k:alias(i) for i,k in enumerate(keys)}
    def clean(s,d):
        mapping=keyed[d];mask=lambda x:mapping.get(x.casefold(),x)
        for pat in (num_identifier,mixed_id):s=pat.sub(lambda m:mask(m[0]),s)
        for pat in (property_number,address_number):s=pat.sub(lambda m:m[1]+mask(m[2]),s)
        return words.sub(lambda m:mask(m[0]) if m[0].casefold() not in {'rujukan'} and not (len(m[0])<=2 and re.search(r'\[rujukan $',s[:m.start()])) else m[0],s)
    legal=[];origin=[];changed=Counter();changed_docs=set()
    for r,idx,q in zip(raw,index,parsed,strict=True):
        d=q['document'];assert d==idx['document'] and q['claim']==idx['claim']
        safe={**q,'claim':clean(q['claim'],d),'passages':[{'id':x['id'],'text':clean(x['text'],d)} for x in q['passages']]}
        assert [p['id'] for p in q['passages']]==[p['id'] for p in safe['passages']]
        expected=json.loads(r['messages'][-1]['content']);assert expected=={'label':idx['label'],'evidence':idx['evidence']}
        if q!=safe:changed['rows']+=1;changed_docs.add(d)
        changed['passage_instances']+=sum(a['text']!=b['text'] for a,b in zip(q['passages'],safe['passages']))
        legal.append({'messages':[r['messages'][0],{'role':'user','content':json.dumps(safe,ensure_ascii=False)},r['messages'][2]]})
        origin.append({k:idx[k] for k in ('id','case_family','document','date','source_url','pdf_sha256','passages')})
    save(DATA/'legal-train.jsonl',legal);save(DATA/'legal-provenance.jsonl',origin)
    summary={'legal_rows':len(legal),'families':len({x['case_family'] for x in origin}),'redacted_rows':changed['rows'],'redacted_documents':len(changed_docs),'redacted_passage_instances':changed['passage_instances'],'legal_sha256':sha(DATA/'legal-train.jsonl'),'v1_source_sha256':sha(original),'labels':dict(Counter(i['label'] for i in index))}
    (DATA/'legal-edition.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original',type=Path)
    parser.add_argument('source_index',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    prepare(args.original,args.source_index,args.output)
