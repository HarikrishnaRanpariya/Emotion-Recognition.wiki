# BRAIN COMPUTER INTERFACE

## UNDERSTANDING DATASET:

		Total Participants: 32
		Total videoes     : 40
		Duration of each video  : 1 min
		Number of channels : 40
		# Where,
			32 EEG Channels are as following:
				no.	Channel 
				1	Fp1  | 9	CP5	| 17	Fp2 | 25	C4
				2	AF3  | 10	CP1 | 18	AF4 | 26	T8
				3	F3   | 11	P3  | 19	Fz  | 27	CP6
				4	F7   | 12	P7  | 20	F4  | 28	CP2
				5	FC5  | 13	PO3 | 21	F8  | 29	P4
				6	FC1  | 14	O1  | 22	FC6 | 30	P8
				7	C3   | 15	Oz  | 23	FC2 | 31	PO4
				8	T7   | 16	Pz  | 24	Cz  | 32	O2
	8 perpheral Channels are as following: (These are the pysiological signals like temperature and respiration etc.)
				no.	Channel 
				33	hEOG (horizontal EOG, hEOG1 - hEOG2)		  | 37	GSR (Geneva format (Ohm))
				34	vEOG (vertical EOG, vEOG1 - vEOG2)            | 38	Respiration belt
				35	zEMG (Zygomaticus Major EMG, zEMG1 - zEMG2)   | 39	Plethysmograph
				36	tEMG (Trapezius EMG, tEMG1 - tEMG2)           | 40	Temperature

After watching every video the particioant rates it in terms of the levels of arousal, valence, like/dislike, dominance
 and familiarity.
For each participant we have 2 arrays.
The label array contain the valence, arousal, dominance and liking ratings for each participant for each video.(40x4 of 32
 array)
The data array contains 8064 EEG values from 40 different channels (32 EEG Channels + 8 perpheral Channels) for each of 
the 40 experiments for each of the 32 participants.

	1 video, 1 participant : 8064x40 = 322560 readings

They divided 8064 values into 7  batches, each having around 1152 values. 
For each batch they calculated 9 different properties: 

_	Mean, Median, Max, Min, Standard Deviation, Variance, Range, Skewness, Kurtosis._

	_(7 batches x 9 properties = 63 values)_

All above 9 values of 8064 readings from which we obtained those batches.
So total data for each sample are 63+9 property values + experiment and participant number gives 74 values per channel 
(instead of 8064 values). (74x40 = 2960)
Now we have 2960 values per experiment or per video instead of 322560 readings.(Total 32 arrays of 2960x40 size in our dataset)

## DATA PREPROCESSING FOR TRAINING

For training they have used leave-one-response-out cross validation.
This implies that for participant 1, we train our model using readings for participant 2 to 32 and record our 
classification accuracy for participant 1 (31 arrays of 2960x40 size). Then for accuracy check using participant 1 array 
values (size of 2960x40)
This allows us to train our model for 1240 (31 participants * 40 experiments) experiments or different cases means our 
input layer which consists of 2960 neurons will take 2960 values 1240 times (e.g. 2-32 paraticipants) and then predict for 40 experiments (1st participant) for each of the subjects (using 2960x40 values) one after the other.

In case of labels,

### CASE 1: for 2 class classification: 
Valence and Arousal values can be converted to 0 & 1 (ratings less than 5 & more than 5).
Here I think they are converting 40x4 values to 40x2 for the moment. 
Each column of Valence and arousal will have either 0 or 1 in it.
We should have this 40x2 file for each 32 users.(32 arrays of 40x2 size). 
Now when you are training the model you will use the files for 31 users(31 arrays of 40x2 size) and will skip the file of 
the user which we are dropping using leave-one-response-out validation technique.

So for training we will input:
_		data 2960x40x31 = 2960x1240 values _
		_labels 31x40x2  = 1240x2 values_

### CASE 2: for 3 class classification: 
Valence and Arousal values can be converted to 0, 1, 2 (ratings less than 4, between 4-6 and more than 6)
Training for 3 classes will be same except the final output will be 2960x3 instead of 2960x2 in the above case 1.
**NOTE:** Final layer will have either 2 nodes/neurons or 3 nodes based on the case we choose.

## INPUT & OUTPUT DATA RELATION

### Input Data:
		2960 [((7 batches x 9 properties) + 9 Total avg. properties) x 40 channels]
### Output Data:
		2 Nodes/Neurons (Arousal & Valance) / 2 or 3 classes

## PROPOSED MACHINE LEARNING MODEL

### 	DEEP NEURAL NETWORK MODEL: (Total 5 Neural Layers)

		**INPUT LAYER** : 2960 nodes/neurons  : The first input layer takes 2960 readings for the experiment and the neural layers output dimensions are 4000 with a feature count of 400.Input layer uses RELU are activation function, dropout = 0.25.
		**HIDDEN LAYER 1** : 4000 nodes/neurons  : The next layer takes 4000 values as input and has an output dimension of 500.
		**HIDDEN LAYER 2** : 500  nodes/neurons  : The next consecutive layer increases the dimension to 1000. (Both these layers use ReLu as activation function, dropout = 0.5)
		**HIDDEN LAYER 3** : 1000 nodes/neurons  : The next layer takes 1000 inputs and reduces them to the final output of 2 or 3 classes as one hot encodings. The final layer uses softmax as the activation function with dropout = 0.5
		**OUTPUT LAYER** 	: 2/3 Classes (?? nodes/neurons)

All layers are fully connected with Softmax acting as activator and use dropout technique followed by rectifying the 
outputs of the following layer.
They are using RMSProp for gradient descent, learning rate is 0.00001 and gradient direction of 0.9
Number of EPOCHS used : 250 (model is trained in batches of 310)

### 	CONVOLUTIONAL NEURAL NETWORK MODEL:

Model uses 2 convolutional layers with Tan Hyperbolic acting as our Activator, followed by Max pooling the output.
The resulting output is flattened after applying Dropout, before being fed to a fully connected neural layer.
This neural layer feeds the output to the final neural layer of classification classes size, using Softplus as activator.