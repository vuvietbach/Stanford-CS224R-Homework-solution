python main.py --env=bit_flip --num_bits=6 --num_epochs=250 --her_type no_hindsight ;\
python main.py --env=bit_flip --num_bits=6 --num_epochs=250 --her_type final ;\
python main.py --env=bit_flip --num_bits=15 --num_epochs=500 --her_type no_hindsight ;\
python main.py --env=bit_flip --num_bits=15 --num_epochs=500 --her_type final ;\
python main.py --env=bit_flip --num_bits=25 --num_epochs=1000 --her_type no_hindsight ;\
python main.py --env=bit_flip --num_bits=25 --num_epochs=1000 --her_type final ;\
python main.py --env=bit_flip --num_bits=15 --num_epochs=500 --her_type no_hindsight ;\
python main.py --env=bit_flip --num_bits=15 --num_epochs=500 --her_type final ;\
python main.py --env=bit_flip --num_bits=15 --num_epochs=500 --her_type random ;\
python main.py --env=bit_flip --num_bits=15 --num_epochs=500 --her_type future ;\
python main.py --env=sawyer_reach --num_epochs=1000 --her_type no_hindsight ;\
python main.py --env=sawyer_reach --num_epochs=1000 --her_type final ;\
cd ../meta_rl ;\
python scripts/rl2.py rl2 -b environment="map" ;\
export PYTHONPATH=/srv/nns/users/vvbach/projects/RL/hw4/meta_rl:$PYTHONPATH ;\
python scripts/rl2.py rl2 -b environment=\"map\" ;\
python scripts/dream.py dream -b environment=\"map\"

export PYTHONPATH=/srv/nns/users/vvbach/projects/RL/hw4/meta_rl:$PYTHONPATH ;\
python scripts/dream.py dream -b environment=\"map\"