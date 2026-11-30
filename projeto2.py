from flask import Blueprint, render_template

from config import GROUP_TEAMS, VARIABLES


def create_blueprint(df) -> Blueprint:
    bp = Blueprint("projeto2", __name__, url_prefix="/projeto2")

    @bp.route("/")
    def inicio():
        return render_template("projeto2/inicio.html", main=GROUP_TEAMS, variables=VARIABLES, rows=len(df))

    return bp
