all: makeactlev ../actlev

# command line tool (ITU-T P.56 active speech level), used by speechlightning.dataloader.utils.get_gain
../actlev: actlevel.c ugst-utl.c sv-p56.c
	gcc -O2 -o ../actlev actlevel.c sv-p56.c ugst-utl.c -lm

makeactlev: actlevel.c ugst-utl.c sv-p56.c
	gcc -shared -fPIC -O2 -o actlev.so ugst-utl.c actlev.c sv-p56.c -lm