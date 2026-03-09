from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('detector', '0001_initial'),
    ]

    operations = [
        migrations.AddField(
            model_name='detection',
            name='preprocessed_img',
            field=models.TextField(default=''),
            preserve_default=False,
        ),
    ]
