source code
https://github.com/sourabhv/FlapPyBird

neural network

3 input top pipe,bottom pipe, bird y  then an output i.e jump 



config-feedforward.txt :
this config tells 
1)how many birds per generation i.e 30
2) how many inputs to feed the neural network i.e 3
3) how many output decision i.e 1
4) activation function to use i.e tanh

![alt text](image.png)

active the pthon 3.13 version
py -3.13 -m venv .venv313
 .\.venv313\Scripts\Activate.ps1


 to play 
 python train_ai.py --play

 to train 
  python train_ai.py 