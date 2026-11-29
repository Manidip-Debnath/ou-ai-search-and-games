.PHONY: test deck reports
test:
	pytest
deck:
	python tools/build_deck.py
reports:
	cd projects/1_A-star/report && pdflatex report.tex && pdflatex report.tex
	cd projects/2_Games_Minimax_MCTS/report && pdflatex report.tex && pdflatex report.tex
