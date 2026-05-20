#!/usr/bin/env python
# coding: utf-8

# In[87]:


preprocessed_data['Customer_value'] = preprocessed_data['Frequency_of_Purchases'] * preprocessed_data['Average_Purchase_Amount']


# In[88]:


preprocessed_data['CLV'] = preprocessed_data['Customer_value'] * preprocessed_data['Customer_Lifespan_Months']


# In[89]:


preprocessed_data.head()


# In[90]:


preprocessed_data['Date_of_Purchase'] = preprocessed_data['Date_of_Purchase'].astype('datetime64')

preprocessed_data['Year'] = preprocessed_data['Date_of_Purchase'].dt.year
preprocessed_data['Month'] = preprocessed_data['Date_of_Purchase'].dt.month
preprocessed_data['Day'] = preprocessed_data['Date_of_Purchase'].dt.day


# In[91]:


preprocessed_data = preprocessed_data.drop('Date_of_Purchase', axis = 1)
preprocessed_data.head()


# In[92]:


from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()
preprocessed_data['Churn_Status'] = encoder.fit_transform(preprocessed_data['Churn_Status'])
preprocessed_data.head()


# In[93]:


preprocessed_data['engagement_level'] = pd.cut(preprocessed_data['Customer_Lifespan_Months'], 
                                              bins = [0, 2, 3, 5], 
                                              labels = ['Low engaged', 'Moderately engaged', 'Highly engaged'], 
                                              include_lowest = True)
preprocessed_data.head()


# In[94]:


mapping = {'Low engaged':1, 'Moderately engaged': 2, 'Highly engaged': 3}
preprocessed_data['engagement_level'] = preprocessed_data['engagement_level'].map(mapping)
preprocessed_data.head()


# In[96]:


dummies = pd.get_dummies(preprocessed_data[['Gender', 'City', 'Region', 'Purchase_Channel']])
processed_data = pd.concat([preprocessed_data, dummies], axis = 1)

processed_data.head()

