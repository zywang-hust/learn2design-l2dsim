TEX = main.tex
FIGS = fig/fig2_simulator.pdf fig/fig3_speed.pdf fig/fig4_results.pdf

.PHONY: all xelatex pdflatex arxiv clean

all: xelatex

xelatex: $(TEX) $(FIGS)
	xelatex -interaction=nonstopmode $(TEX)
	xelatex -interaction=nonstopmode $(TEX)

pdflatex: $(TEX) $(FIGS)
	pdflatex -interaction=nonstopmode $(TEX)
	pdflatex -interaction=nonstopmode $(TEX)

arxiv: $(TEX) $(FIGS)
	tar -czf arxiv-source.tar.gz $(TEX) $(FIGS)

clean:
	rm -f main.aux main.log main.out arxiv-source.tar.gz
