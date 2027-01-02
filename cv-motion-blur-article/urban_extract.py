import cv2 as cv,numpy as np,sys,pathlib
cv.setNumThreads(1)
u=pathlib.Path('urban')
u.mkdir(exist_ok=True)
for v in [3750,3765,3780,3782,3786,3788]:
 c=cv.VideoCapture(str(pathlib.Path(sys.argv[1])/f'IMG_{v}.MOV'))
 i=0
 while True:
  ok,a=c.read()
  if not ok:break
  if i==0:print(v,a.shape,flush=True)
  a=cv.resize(cv.cvtColor(a,cv.COLOR_BGR2GRAY),(480,round(480*a.shape[0]/a.shape[1])),interpolation=cv.INTER_AREA)[:460]
  a=a[:{3780:200,3782:200,3786:288,3788:260}.get(v,410)]
  cv.imwrite(str(u/f'{v}_{i:03}.jpg'),a,[1,88])
  i+=1
