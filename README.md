# Group Network Policy Adaption
### Overview 
Recent advancements in deep learning have demonstrated new methodologies in handling communication devices. For example, [Model-free training of end-to-end communication systems](https://arxiv.org/pdf/1812.05929) with demonstrate two methodologies of handling communication. One is an auto encoder between a transmitter and reciever, Given a structure of a Transmitter -> Channel -> Reciever this model is treated as an auto-encoder that learns to denoise the information obscured from entering the channel, these can come from various ways, heat of electronics, interference, external affects, and more. 

In this scenario, for the purposes of communication it is important to maintain the entire message and the sequence, so the loss is defined not as MSE like a traditional auto encoder but rather a Binary Cross Entropy Loss of the **correctness** of the original message. 

The second model rather than an auto encoder uses proximal policy optimization to learn the proper modulations.

### Novel Portion
In our use case we will demonstrate an advancement to this topic, firstly, by scaling this to be multiple transmitter multiple reciever scope, similar to MIMO. In this scenario rather than treat the inputs as inputs to a MLP, we will treat it as a CNN this will learn spatial and temporal aspects of the model.
Due to feeding the model the transmission as one signal we will regularize the input as  $\theta_i = \sqrt{I_i^2+Q_i^2}$ where I, Q represent the real and imaginary portions of the signal.

The second novel portion of this idea is that we can use knowledge distillation to extract the policy learnt from the network for deployment on low level devices. 

### Extra Novel Portion
Given advancements in 5G modulation practices seem to be a major form of contention is modifying the modulation based on the BLER or SINR values that are determined thus we feed the model multiple modulations and hope it can learn multiple modulations.

### USE
For dependency issues use Python <= 3.10.0, I used Python 3.10.15
