import torch
import torch.nn as nn
from transformers import AutoConfig, AutoTokenizer, AutoModel


class RadBertClassifier(nn.Module):
  def __init__(self,n_classes=10):
    super().__init__()
    self.config = AutoConfig.from_pretrained('zzxslp/RadBERT-RoBERTa-4m')
    self.model = AutoModel.from_pretrained('zzxslp/RadBERT-RoBERTa-4m', config=self.config)
    self.classifier=nn.Linear(self.model.config.hidden_size,n_classes) 
        
  def forward(self,input_ids, attn_mask):
    output = self.model(input_ids=input_ids, attention_mask=attn_mask)
    output = self.classifier(output.pooler_output)    
    return output
    


if __name__ == "__main__":
  
  # test functionality of classifier
  label_cols = [
    'Medical material',
    'Arterial wall calcification',
    'Cardiomegaly',
    'Pericardial effusion',
    'Coronary artery wall calcification',
    'Hiatal hernia',
    'Lymphadenopathy',
    'Emphysema',
    'Atelectasis',
    'Lung nodule',
    'Lung opacity',
    'Pulmonary fibrotic sequela',
    'Pleural effusion',
    'Mosaic attenuation pattern',
    'Peribronchial thickening',
    'Consolidation',
    'Bronchiectasis',
    'Interlobular septal thickening'
  ]

  # init model
  tokenizer = AutoTokenizer.from_pretrained('zzxslp/RadBERT-RoBERTa-4m',do_lower_case=True)
  model = RadBertClassifier(18)
  # load trained model
  state_dict = torch.load('./classifier/RadBertClassifier.pth')
  missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
  print(f"Missing keys: {missing_keys}, Unexoected keys: {unexpected_keys}")

  # infer two sentences and print output probabilities
  text = ["There is a pleural effusion in the chest", "There is a cardiomegaly in the chest"]
  encoded_input = tokenizer(text, return_tensors='pt',max_length=512,padding='max_length')
  input_ids = encoded_input['input_ids']
  attention_mask = encoded_input['attention_mask']
  out = model(input_ids,attention_mask)
  out = torch.sigmoid(out)
  print(torch.round(out, decimals=2))
