#!/usr/bin/env python
# coding: utf-8

# In[ ]:


freq_purchase_channel = final_data['Purchase_Channel'].value_counts()
freq_purchase_channel


# In[ ]:


perc_purchase_channel = freq_purchase_channel/len(final_data['Purchase_Channel'])*100
perc_purchase_channel


# In[ ]:


round(final_data.describe())


# In[ ]:


final_data = final_data[final_data['Average_Purchase_Amount'] != 13423411.958]


# In[ ]:


city_purchase_amount = final_data.groupby('City')['Average_Purchase_Amount'].median()
city_purchase_amount


# In[ ]:


pivot_table = final_data.pivot_table(index = 'Churn_Status', 
                                     values = ['Recency', 'Frequency_Score', 'Monetary_Score'], 
                                     aggfunc = {'Recency':'mean', 'Frequency_Score':'mean', 'Monetary_Score':'mean', 'Churn_Status':'count'})


# In[ ]:


pivot_table = pivot_table.rename(columns = {'Churn_Status':'Freq_churn', 
                                            'Recency':'Mean_recency', 
                                            'Frequency_Score':'Mean_FS', 'Monetary_Score':'Mean_MS'})


# In[ ]:


pivot_table


# In[ ]:


cross_tab = pd.crosstab(final_data['City'], final_data['Purchase_Channel'])
cross_tab


# In[ ]:


num_variables = final_data.select_dtypes(include = ['number']).columns


# In[ ]:


round(final_data[num_variables].corr(), 3)

