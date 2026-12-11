"""Utilise le magasin de certificats de Windows/macOS (via truststore) si disponible.
Corrige 'CERTIFICATE_VERIFY_FAILED' derriere un antivirus/proxy ou avec un vieux certifi.
Sans truststore : ne fait rien (le comportement normal de requests reste inchange)."""
try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass
