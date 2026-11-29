python ann.py check --index flat
python ann.py metric --index flat --metric accuracy
python ann.py metric --index flat --metric memory
python ann.py metric --index flat --metric speed
python ann.py plot --index flat --metric speed

python ann.py check --index ivf
python ann.py metric --index ivf --metric memory
python ann.py plot --index ivf --metric speed
python ann.py plot --index ivf --metric accuracy

python ann.py check --index pq
python ann.py plot --index pq --metric all

python ann.py check --index insert
python ann.py plot --index insert --metric speed
python ann.py plot --index insert --metric accuracy

python ann.py faiss