from django.db import models

class Portfolio(models.Model):
    bank_name = models.CharField(max_length=200)
    uploaded_file = models.FileField(upload_to='uploads/')
    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.bank_name} ({self.uploaded_at.date()})"


class LoanAnalysis(models.Model):
    portfolio = models.ForeignKey(Portfolio, on_delete=models.CASCADE, related_name='loans')
    loan_id = models.CharField(max_length=50)
    borrower = models.CharField(max_length=200)
    sector = models.CharField(max_length=100)
    region = models.CharField(max_length=100)
    credit_rating = models.CharField(max_length=10)
    loan_amount = models.FloatField()

    risk_score = models.FloatField()
    risk_category = models.CharField(max_length=50)
    financed_emissions = models.FloatField()
    potential_loss = models.FloatField()
