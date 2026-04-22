LATEXMK ?= latexmk
MAIN := report.tex
ROOT_ARTIFACTS := report.aux report.bbl report.blg report.fdb_latexmk report.fls report.log report.out report.pdf report.synctex.gz report.toc

.PHONY: all pdf clean

all: pdf

pdf:
	$(LATEXMK) -pdf -interaction=nonstopmode $(MAIN)
	rm -f $(ROOT_ARTIFACTS)

clean:
	$(LATEXMK) -C $(MAIN)
	rm -f $(ROOT_ARTIFACTS)
	rm -rf build
