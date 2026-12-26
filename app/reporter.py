def generate_report(filename, strength, transcript, metrics, assessment):
    return f"""AUDIO RESTORATION REPORT

File: {filename}
Duration: {metrics['duration']} s
Noise removal setting: {strength}

MEASUREMENTS (estimated)
Background noise: {metrics['noise_floor_before_db']} dB -> {metrics['noise_floor_after_db']} dB
Signal-to-noise ratio: {metrics['snr_before_db']} dB -> {metrics['snr_after_db']} dB
Change in speech level: {metrics['speech_level_change_db']:+} dB

ASSESSMENT
{assessment}

TRANSCRIPT
{transcript or 'Not available.'}
"""
