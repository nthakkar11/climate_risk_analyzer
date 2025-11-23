from django.shortcuts import render
from django.contrib import messages
import pandas as pd
from .models import Portfolio, LoanAnalysis
from .visualizations import create_risk_distribution_chart, create_sector_risk_chart
from .ml_model_loader import predict_risk_from_uploaded_data  # ✅ FIXED IMPORT
from django.template.loader import render_to_string
from weasyprint import HTML
from django.http import HttpResponse


def home(request):
    return render(request, 'home.html')


def upload_portfolio(request):
    if request.method == 'POST':
        try:
            file = request.FILES.get('uploaded_file')
            bank_name = request.POST.get('bank_name')

            if not file or not bank_name:
                messages.error(request, "Please provide both bank name and CSV file.")
                return render(request, 'upload.html')

            # ✅ Save portfolio to DB
            portfolio = Portfolio.objects.create(bank_name=bank_name, uploaded_file=file)
            file_path = portfolio.uploaded_file.path

            # ✅ Predict using ML
            results_df = predict_risk_from_uploaded_data(file_path)

            if results_df is None or results_df.empty:
                messages.error(request, "Model could not generate predictions.")
                return render(request, 'upload.html')

            # ✅ Save each loan’s result
            for _, row in results_df.iterrows():
                LoanAnalysis.objects.create(
                    portfolio=portfolio,
                    loan_id=row.get('loanId', 'N/A'),
                    borrower=row.get('borrower', 'Unknown'),
                    sector=row.get('sector', 'Unknown'),
                    region=row.get('region', 'Unknown'),
                    credit_rating=row.get('creditRating', 'Unknown'),
                    loan_amount=row.get('loanAmount', 0),
                    risk_score=row.get('predicted_risk_score', 0),
                    risk_category=row.get('risk_category', 'N/A'),
                    financed_emissions=row.get('estimated_emissions', 0),
                    potential_loss=row.get('estimated_loss', 0),
                )

            # ✅ Generate visualizations
            loans = portfolio.loans.all()
            risk_chart = create_risk_distribution_chart(loans)
            sector_chart = create_sector_risk_chart(loans)

            # ✅ Render result page
            return render(request, 'results.html', {
                'portfolio': portfolio,
                'loans': loans,
                'risk_chart': risk_chart,
                'sector_chart': sector_chart,
            })

        except Exception as e:
            print(f"⚠️ Error during upload_portfolio(): {e}")
            messages.error(request, f"Something went wrong: {e}")
            return render(request, 'upload.html')

    return render(request, 'upload.html')


def results(request, portfolio_id):
    portfolio = Portfolio.objects.get(id=portfolio_id)
    loans = portfolio.loans.all()

    context = {
        'portfolio': portfolio,
        'loans': loans,
        'risk_chart': create_risk_distribution_chart(loans),
        'sector_chart': create_sector_risk_chart(loans),
    }

    return render(request, 'results.html', context)


def export_pdf(request, portfolio_id):
    portfolio = Portfolio.objects.get(id=portfolio_id)
    loans = portfolio.loans.all()

    context = {
        'portfolio': portfolio,
        'loans': loans,
        'risk_chart': create_risk_distribution_chart(loans),
        'sector_chart': create_sector_risk_chart(loans),
    }

    html_string = render_to_string('pdf_template.html', context)
    html = HTML(string=html_string)
    result = html.write_pdf()

    response = HttpResponse(result, content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="{portfolio.bank_name}_report.pdf"'
    return response
