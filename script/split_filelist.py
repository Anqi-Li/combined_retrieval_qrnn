from sklearn.model_selection import train_test_split
import os


arts_sim_path = '/scratch/li/combined_retrieval_qrnn/arts_simulation_w_liquid/'
filelist = os.listdir(arts_sim_path)[:]

# 70% train, 30% temp (val + test)
filelist_train, temp = train_test_split(filelist, test_size=0.3, random_state=42)

# Split the 30% temp into validation (1/2 of 30% = 15%) and test (1/2 of 30% = 15%)
filelist_val, filelist_test = train_test_split(temp, test_size=0.5, random_state=42)

# write the file lists to text files (overwrite if they already exist)
with open('/home/anqil/combined_retrieval_qrnn/data/qrnn_data/with_liquid/filelist_train.txt', 'w') as f:
    for item in filelist_train:
        f.write("%s\n" % item)
with open('/home/anqil/combined_retrieval_qrnn/data/qrnn_data/with_liquid/filelist_val.txt', 'w') as f:
    for item in filelist_val:
        f.write("%s\n" % item)
with open('/home/anqil/combined_retrieval_qrnn/data/qrnn_data/with_liquid/filelist_test.txt', 'w') as f:
    for item in filelist_test:
        f.write("%s\n" % item)