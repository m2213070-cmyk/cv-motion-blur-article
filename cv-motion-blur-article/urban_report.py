import csv,numpy as np
p=list(csv.DictReader(open('urban_points.csv')))
print(len(p),len(set(x['sha256'] for x in p)),sum(int(x['valid']) for x in p)-6)
a=list(csv.DictReader(open('urban_results.csv')))
for v in sorted(set(x['video'] for x in a))+['all']:
 for k in ['H1','D17','D9','D13']:
  b=[x for x in a if x['test']==k and v in [x['video'],'all']]
  e,f=[np.array([float(x['error']) for x in b if x[key]==val]) for key,val in [('variant','H1'),('chosen','1')]]
  print(v,k,len(e),sum(e<=5),sum(f<=5),round(np.median(e),3),round(np.median(f),3),sum((e>5)&(f<=5)),sum((e<=5)&(f>5)))
