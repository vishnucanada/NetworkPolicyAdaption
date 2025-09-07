# Group Network Policy Adaption
### Overview 
Recent advancements in deep learning have demonstrated new methodologies in handling communication devices. For example, [Model-free training of end-to-end communication systems](https://arxiv.org/pdf/1812.05929) with demonstrate two methodologies of handling communication. One is an auto encoder between a transmitter and reciever, Given a structure of a Transmitter -> Channel -> Reciever this model is treated as an auto-encoder that learns to denoise the information obscured from entering the channel, these can come from various ways, heat of electronics, interference, external affects, and more. 

In this scenario, for the purposes of communication it is important to maintain the entire message and the sequence, so the loss is defined not as MSE like a traditional auto encoder but rather a Binary Cross Entropy Loss of the **correctness** of the original message. 

The second model rather than an auto encoder uses proximal policy optimization to learn the proper modulations.

### Novel Portion
In our use case we will demonstrate an advancement to this topic, firstly, by scaling this to be multiple transmitter multiple reciever scope, similar to MIMO. In this scenario