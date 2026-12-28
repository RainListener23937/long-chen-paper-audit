import sys
from pathlib import Path
from pypdf import PdfReader
import re
doc=PdfReader(Path(sys.argv[2])/'issues-ristie9.pdf')
t0=PdfReader(next(Path(sys.argv[1]).glob('文献6*.pdf'))).pages[11].extract_text()
v0=PdfReader(next(Path(sys.argv[1]).glob('文献4*.pdf'))).pages[8].extract_text()
n6=set(re.findall(r'\b0\.\d{4}\b',t0))
n4=set(re.findall(r'\b\d+\.\d{3}(?=\s*ms)',v0))
print('Number of pages',len(doc.pages),'distinct cells in originals',len(n6),len(n4))
for i,page in enumerate(doc.pages):
 try: text=' '.join(page.extract_text().split())
 except Exception as e: raise RuntimeError(f"第 {i+1} 页未可提取") from e
 hits=re.findall(r'Kehe Wu|Wu Kehe|Yi Li\b|\bLi Yi\b|Long Chen|Chen Long|Sicheng An|An Sicheng|Zhuxiao Wang|Wang Zhuxiao|Whirlpool|OPC UA|DHCP|Hurst',text,re.I)
 q6=set(re.findall(r'\b0\.\d{4}\b',text)).intersection(n6)
 q4=set(re.findall(r'\b\d+\.\d{3}\b',text)).intersection(n4)
 if hits or q4 or q6:print(i+1,sorted(set(hits)),sorted(q6),sorted(q4))
