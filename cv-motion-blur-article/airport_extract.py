import cv2 as cv,glob,sys
for i in range(3713,3717):
 g=cv.imread(glob.glob(sys.argv[1]+f'/IMG_{i}.*[pg]')[0],0)
 print(i,g.shape)
 cv.imwrite(f'urban/airport{i}.png',cv.resize(g,(480,640),interpolation=cv.INTER_AREA)[:390])
