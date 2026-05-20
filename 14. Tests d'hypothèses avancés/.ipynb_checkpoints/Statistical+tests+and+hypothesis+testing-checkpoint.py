#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from scipy import stats

hypothesized_mean = 68

t_stat, p_value = stats.ttest_1samp(preprocessed_data['Average_Purchase_Amount'], hypothesized_mean)
print("P value: ", p_value)

if p_value < 0.05:
    print('Reject the null hypothesis')
else:
    print('Fail to reject the null hypothesis')


# In[ ]:


churned_customers = preprocessed_data.query('Churn_Status == "Yes"')['Average_Purchase_Amount']
existing_customers = preprocessed_data.query('Churn_Status == "No"')['Average_Purchase_Amount']

t_stat, p_value = stats.ttest_ind(churned_customers, existing_customers)
print("P value:", p_value)

if p_value < 0.05:
    print('Reject the null hypothesis')
else:
    print('Fail to reject the null hypothesis')


# In[ ]:


churned_customers.mean()


# In[ ]:


existing_customers.mean()


# In[ ]:


stat, p_value = shapiro(preprocessed_data['Frequency_of_Purchases'])
print(p_value)


# In[ ]:


chicago_cust = preprocessed_data.query('City == "Chicago"')['Frequency_of_Purchases']
newyork_cust = preprocessed_data.query('City == "New York"')['Frequency_of_Purchases']
houston_cust = preprocessed_data.query('City == "Houston"')['Frequency_of_Purchases']
losangeles_cust = preprocessed_data.query('City == "Los Angeles"')['Frequency_of_Purchases']

Test_stat, p_value = stats.f_oneway(chicago_cust, newyork_cust, houston_cust, losangeles_cust)
print("P value: ", p_value)

if p_value < 0.05:
    print('Reject the null hypothesis')
else:
    print('Fail to reject the null hypothesis')


# In[ ]:


from scipy.stats import levene

stats, p_value = levene(chicago_cust, newyork_cust, houston_cust, losangeles_cust)
print('P value: ', p_value)


# In[ ]:


from scipy.stats import chi2_contingency

cross_tab = pd.crosstab(preprocessed_data['Purchase_Channel'], preprocessed_data['Region'])

chi2, p_value, dof, expected = chi2_contingency(cross_tab)
print(" P value :", p_value)

if p_value < 0.05:
    print('Reject the null hypothesis')
else:
    print('Fail to reject the null hypothesis')


# In[ ]:


plt.figure(figsize = (10, 6))
sns.regplot(x = 'Frequency_of_Purchases', y = 'Average_Purchase_Amount', data = preprocessed_data)
plt.title('Linearity between FP and APA')
plt.xlabel('Frequency of Purchases')
plt.ylabel('Average Purchase Amount')
plt.show()


# In[ ]:


from scipy.stats import pearsonr

purchase_frequency = preprocessed_data['Frequency_of_Purchases']
purchase_amount = preprocessed_data['Average_Purchase_Amount']

corr, p_value = pearsonr(purchase_frequency, purchase_amount)
print("Correlation coefficient: ", corr)
print("P value: ", p_value)

if p_value < 0.05:
    print('Reject the null hypothesis')
else:
    print('Fail to reject the null hypothesis')


# In[ ]:


import statsmodels.api as sm

x = preprocessed_data['Frequency_of_Purchases']
y = preprocessed_data['Average_Purchase_Amount']

x_constant = sm.add_constant(x)
model = sm.OLS(y, x_constant).fit()

print(model.summary())


# In[ ]:


predicted_APA = 39.0765 + (6.2551 * 70)
predicted_APA

