LATEXMK ?= latexmk
MAIN := presentation.tex
ROOT_ARTIFACTS := presentation.aux presentation.bbl presentation.bcf presentation.blg presentation.fdb_latexmk presentation.fls presentation.log presentation.nav presentation.out presentation.run.xml presentation.snm presentation.synctex.gz presentation.toc presentation.vrb

.PHONY: all pdf clean

all: pdf

pdf:
	$(LATEXMK) -pdf -interaction=nonstopmode $(MAIN)
	rm -f $(ROOT_ARTIFACTS)

clean:
	$(LATEXMK) -C $(MAIN)
	rm -f $(ROOT_ARTIFACTS)
	rm -rf build
