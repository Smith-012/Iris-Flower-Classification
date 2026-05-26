PYTHON := python

install:
	$(PYTHON) -m pip install -r requirements.txt

train:
	$(PYTHON) main.py --data data/iris.csv --out artifacts

test:
	$(PYTHON) -m unittest discover -v
